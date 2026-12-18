package rs.synop.foundation;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFoundation;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 wrapper over Foundation #2 ({@code synop-opschema}, 10 C99 ABI functions
 * and 6 C99 POD structs).
 */
public final class OpSchema {
    private OpSchema() {}

    // =========================================================================
    // POD & Input DTO Records
    // =========================================================================

    public record OpDescriptorInfo(
            int opcode,
            int arityIn,
            int arityOut,
            int argCount,
            int returnCount,
            long flags,
            String name,
            String qualifiedName,
            String opNamespace,
            String domain,
            String adjointPolicy,
            String doc) {}

    public record OpNumericPolicyInfo(
            long lowPrecAllowMask,
            int fp32CoordOperandMask,
            String inputPromoteRule,
            String coordAndAuxGuard,
            String fwdAccumDtype,
            String bwdAccumDtype,
            String minReduceDtype) {}

    public record OpDetailsInfo(
            int opcode,
            int argCount,
            int returnCount,
            String name,
            String qualifiedName,
            String domain,
            String adjointPolicy,
            String argsSummary,
            String returnsSummary,
            String doc) {}

    public record TensorInputSpec(long[] dims, String dtype) {
        public TensorInputSpec {
            Objects.requireNonNull(dims, "dims");
            Objects.requireNonNull(dtype, "dtype");
            dims = dims.clone();
        }
    }

    public record InferredTensorMeta(long[] dims, int rank, String format) {}

    public record CompileContextCheck(
            String stance,
            String execMode,
            String sdpaPref,
            String denormalMode,
            boolean allowsRecompile,
            boolean isLazy) {}

    public record OpSchemaSlotCatalog(
            int schemaAbiVersion,
            int coreOpTableLen,
            int coreOpSlotsLen,
            int activeSlotCount,
            int pathIdBytes,
            int regionIdBytes,
            int shardingSpecIdBytes,
            int symDimIdBytes,
            int aliasGroupIdBytes) {}

    // =========================================================================
    // Core Operator Table & Introspection
    // =========================================================================

    public static int totalDefinedCoreOps() {
        try {
            return (int) NativeFoundation.SYNOP_OPSCHEMA_TOTAL_DEFINED_CORE_OPS.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static long listCount() {
        try {
            return (long) NativeFoundation.SYNOP_OPSCHEMA_LIST_COUNT.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OpDescriptorInfo> getAt(long idx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.OP_DESCRIPTOR_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_GET_AT.invokeExact(idx, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readOpDescriptor(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<List<OpDescriptorInfo>> allOps() {
        long n = listCount();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "op list count overflow: " + n);
        }
        List<OpDescriptorInfo> ops = new ArrayList<>((int) n);
        for (long i = 0; i < n; i++) {
            SynopResult<OpDescriptorInfo> res = getAt(i);
            if (res.isErr()) {
                return SynopResult.err(res.error());
            }
            ops.add(res.unwrap());
        }
        return SynopResult.ok(List.copyOf(ops));
    }

    public static SynopResult<OpDescriptorInfo> getOp(int opcode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.OP_DESCRIPTOR_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_GET_OP.invokeExact(opcode, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readOpDescriptor(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OpDescriptorInfo> getOpByName(String name) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment nameSeg = allocCString(arena, name);
            MemorySegment out = arena.allocate(NativeFoundation.OP_DESCRIPTOR_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_GET_OP_BY_NAME.invokeExact(
                    nameSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(readOpDescriptor(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OpNumericPolicyInfo> getNumericPolicy(int opcode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.OP_NUMERIC_POLICY_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_GET_NUMERIC_POLICY.invokeExact(
                    opcode, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OpNumericPolicyInfo(
                    (long) NativeFoundation.VH_OP_POLICY_LOW_PREC_ALLOW_MASK.get(out, 0L),
                    (int) NativeFoundation.VH_OP_POLICY_FP32_COORD_OPERAND_MASK.get(out, 0L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_POLICY_INPUT_PROMOTE_RULE, 48L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_POLICY_COORD_AND_AUX_GUARD, 48L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_POLICY_FWD_ACCUM_DTYPE, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_POLICY_BWD_ACCUM_DTYPE, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_POLICY_MIN_REDUCE_DTYPE, 32L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OpDetailsInfo> getOpDetails(int opcode) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.OP_DETAILS_INFO_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_GET_OP_DETAILS.invokeExact(
                    opcode, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OpDetailsInfo(
                    (int) NativeFoundation.VH_OP_DETAILS_OPCODE.get(out, 0L),
                    (int) NativeFoundation.VH_OP_DETAILS_ARG_COUNT.get(out, 0L),
                    (int) NativeFoundation.VH_OP_DETAILS_RETURN_COUNT.get(out, 0L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_NAME, 64L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_QUALIFIED_NAME, 96L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_DOMAIN, 48L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_ADJOINT_POLICY, 64L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_ARGS_SUMMARY, 256L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_RETURNS_SUMMARY, 256L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_OP_DETAILS_DOC, 256L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Meta Inference, CompileContext Check & Slot Catalog
    // =========================================================================

    public static SynopResult<List<InferredTensorMeta>> inferCoreOpMeta(
            int opcode, List<TensorInputSpec> inputs) {
        if (inputs == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "inputs must not be null");
        }
        int inputCount = inputs.size();
        long[] ranks = new long[inputCount];
        int totalDims = 0;
        for (int i = 0; i < inputCount; i++) {
            TensorInputSpec spec = inputs.get(i);
            if (spec == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "inputs[" + i + "] is null");
            }
            ranks[i] = spec.dims().length;
            totalDims += spec.dims().length;
        }
        long[] dimsFlat = new long[totalDims];
        int cursor = 0;
        for (TensorInputSpec spec : inputs) {
            long[] d = spec.dims();
            System.arraycopy(d, 0, dimsFlat, cursor, d.length);
            cursor += d.length;
        }

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ranksSeg = ranks.length == 0
                    ? arena.allocate(ValueLayout.JAVA_LONG, 1L)
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, ranks);
            MemorySegment dimsSeg = dimsFlat.length == 0
                    ? arena.allocate(ValueLayout.JAVA_LONG, 1L)
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dimsFlat);
            MemorySegment dtypesPtrs = arena.allocate(
                    ValueLayout.ADDRESS, Math.max(1L, inputCount));
            for (int i = 0; i < inputCount; i++) {
                MemorySegment cstr = arena.allocateFrom(inputs.get(i).dtype(), StandardCharsets.UTF_8);
                dtypesPtrs.setAtIndex(ValueLayout.ADDRESS, i, cstr);
            }

            long outCap = 4L;
            MemorySegment outMetas = arena.allocate(
                    NativeFoundation.INFERRED_TENSOR_META_LAYOUT, outCap);
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);

            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_INFER_CORE_OP_META.invokeExact(
                    opcode,
                    (long) inputCount,
                    ranksSeg,
                    dimsSeg,
                    (long) totalDims,
                    dtypesPtrs,
                    outMetas,
                    outCap,
                    outCount);
            long count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            if (status != SynopStatus.OK.code() && count > outCap) {
                outCap = count;
                outMetas = arena.allocate(NativeFoundation.INFERRED_TENSOR_META_LAYOUT, outCap);
                status = (int) NativeFoundation.SYNOP_OPSCHEMA_INFER_CORE_OP_META.invokeExact(
                        opcode,
                        (long) inputCount,
                        ranksSeg,
                        dimsSeg,
                        (long) totalDims,
                        dtypesPtrs,
                        outMetas,
                        outCap,
                        outCount);
                count = outCount.get(ValueLayout.JAVA_LONG, 0L);
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeFoundation.INFERRED_TENSOR_META_LAYOUT.byteSize();
            List<InferredTensorMeta> result = new ArrayList<>((int) count);
            for (long i = 0; i < count; i++) {
                MemorySegment elem = outMetas.asSlice(i * stride, stride);
                int rank = (int) NativeFoundation.VH_INFERRED_META_RANK.get(elem, 0L);
                int clampedRank = Math.max(0, Math.min(rank, 8));
                long[] outDims = new long[clampedRank];
                for (int d = 0; d < clampedRank; d++) {
                    outDims[d] = elem.get(
                            ValueLayout.JAVA_LONG,
                            NativeFoundation.OFF_INFERRED_META_DIMS + (long) d * Long.BYTES);
                }
                String format = NativeFoundation.readFixedCString(
                        elem, NativeFoundation.OFF_INFERRED_META_FORMAT, 64L);
                result.add(new InferredTensorMeta(outDims, rank, format));
            }
            return SynopResult.ok(List.copyOf(result));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<CompileContextCheck> checkCompileContext(
            String stance,
            String execMode,
            String sdpaPref,
            boolean flushDenormals,
            int frameCount,
            int accumCount) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment stanceSeg = allocCString(arena, stance);
            MemorySegment execModeSeg = allocCString(arena, execMode);
            MemorySegment sdpaPrefSeg = allocCString(arena, sdpaPref);
            MemorySegment out = arena.allocate(NativeFoundation.COMPILE_CONTEXT_CHECK_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_CHECK_COMPILE_CONTEXT.invokeExact(
                    stanceSeg, execModeSeg, sdpaPrefSeg, flushDenormals, frameCount, accumCount, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CompileContextCheck(
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_COMPILE_CTX_STANCE, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_COMPILE_CTX_EXEC_MODE, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_COMPILE_CTX_SDPA_PREF, 32L),
                    NativeFoundation.readFixedCString(
                            out, NativeFoundation.OFF_COMPILE_CTX_DENORMAL_MODE, 32L),
                    ((byte) NativeFoundation.VH_COMPILE_CTX_ALLOWS_RECOMPILE.get(out, 0L)) != 0,
                    ((byte) NativeFoundation.VH_COMPILE_CTX_IS_LAZY.get(out, 0L)) != 0));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<OpSchemaSlotCatalog> slotCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeFoundation.OPSCHEMA_SLOT_CATALOG_LAYOUT);
            int status = (int) NativeFoundation.SYNOP_OPSCHEMA_SLOT_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OpSchemaSlotCatalog(
                    (int) NativeFoundation.VH_SLOT_SCHEMA_ABI_VERSION.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_CORE_OP_TABLE_LEN.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_CORE_OP_SLOTS_LEN.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_ACTIVE_SLOT_COUNT.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_PATH_ID_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_REGION_ID_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_SHARDING_SPEC_ID_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_SYM_DIM_ID_BYTES.get(out, 0L),
                    (int) NativeFoundation.VH_SLOT_ALIAS_GROUP_ID_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal Helpers
    // =========================================================================

    private static OpDescriptorInfo readOpDescriptor(MemorySegment out) {
        return new OpDescriptorInfo(
                (int) NativeFoundation.VH_OP_DESC_OPCODE.get(out, 0L),
                (int) NativeFoundation.VH_OP_DESC_ARITY_IN.get(out, 0L),
                (int) NativeFoundation.VH_OP_DESC_ARITY_OUT.get(out, 0L),
                (int) NativeFoundation.VH_OP_DESC_ARG_COUNT.get(out, 0L),
                (int) NativeFoundation.VH_OP_DESC_RETURN_COUNT.get(out, 0L),
                (long) NativeFoundation.VH_OP_DESC_FLAGS.get(out, 0L),
                NativeFoundation.readFixedCString(out, NativeFoundation.OFF_OP_DESC_NAME, 64L),
                NativeFoundation.readFixedCString(
                        out, NativeFoundation.OFF_OP_DESC_QUALIFIED_NAME, 96L),
                NativeFoundation.readFixedCString(
                        out, NativeFoundation.OFF_OP_DESC_NAMESPACE, 32L),
                NativeFoundation.readFixedCString(out, NativeFoundation.OFF_OP_DESC_DOMAIN, 48L),
                NativeFoundation.readFixedCString(
                        out, NativeFoundation.OFF_OP_DESC_ADJOINT_POLICY, 64L),
                NativeFoundation.readFixedCString(out, NativeFoundation.OFF_OP_DESC_DOC, 256L));
    }

    private static MemorySegment allocCString(Arena arena, String s) {
        return s == null ? MemorySegment.NULL : arena.allocateFrom(s, StandardCharsets.UTF_8);
    }
}
