package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Idiomatic Java 23 entrypoints for SynOP Layer 1/2 Static SSA Graph IR, Compiler Passes,
 * Alias/Guard Analysis, SymEngine &amp; Tiered JIT ({@code synop_c_graph.h}, 83 symbols, 5 PODs).
 */
public final class Graph {
    private Graph() {}

    /**
     * Emits native x86_64 AVX2 machine code for a 1D elementwise vector-add kernel using
     * two-phase sizing ({@code totalElems == 0} defaults to 1024 in native code).
     */
    public static SynopResult<byte[]> emitX8664Avx2AddKernel(int totalElems) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_GRAPH_EMIT_X86_64_AVX2_ADD_KERNEL.invokeExact(
                    totalElems, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new byte[0]);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len);
            status = (int) NativeGraph.SYNOP_GRAPH_EMIT_X86_64_AVX2_ADD_KERNEL.invokeExact(
                    totalElems, buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_BYTE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Validates a SPIR-V binary payload and returns its 32-bit word count. */
    public static SynopResult<Integer> verifySpirvBinary(byte[] bytes) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = bytes == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes);
            long len = bytes == null ? 0L : bytes.length;
            MemorySegment outWords = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_VERIFY_SPIRV_BINARY.invokeExact(
                    seg, len, outWords);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outWords.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Populates the live Layer 1/2 {@code synop-graph} compiler capability catalog. */
    public static SynopResult<GraphCompilerCatalog> compilerCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeGraph.GRAPH_COMPILER_CATALOG_LAYOUT);
            int status = (int) NativeGraph.SYNOP_GRAPH_COMPILER_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GraphCompilerCatalog(
                    (int) NativeGraph.VH_CAT_PUB_USE_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeGraph.VH_CAT_CACHED_CPU_JIT_KERNELS.get(out, 0L),
                    (int) NativeGraph.VH_CAT_CODEGEN_TARGET_COUNT.get(out, 0L),
                    (int) NativeGraph.VH_CAT_ATTENTION_MASK_COUNT.get(out, 0L),
                    (int) NativeGraph.VH_CAT_JIT_TIER_COUNT.get(out, 0L),
                    ((byte) NativeGraph.VH_CAT_HOST_SUPPORTS_NATIVE_JIT.get(out, 0L)) != 0,
                    ((byte) NativeGraph.VH_CAT_CUDA_SUPPORTS_GRAPH_CAPTURE.get(out, 0L)) != 0,
                    NativeGraph.readFixedCString(out, NativeGraph.OFF_CAT_CPU_BACKEND_NAME, 48L),
                    NativeGraph.readFixedCString(out, NativeGraph.OFF_CAT_CUDA_BACKEND_NAME, 56L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
