package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.InjectionMode;
import rs.synop.nn.NnOutputs.LinearAttnOutput;
import rs.synop.nn.NnOutputs.LoopedBlockOutput;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 3 of {@code synop_c_nn.h}: MultiHeadAttention, UniversalAttention (GQA/Bidirectional/MLA),
 * SparseAttention, KvCompressor, LinearAttention, HybridBlock, and LoopedBlock.
 */
public final class AttentionModules {
    private AttentionModules() {}

    // =========================================================================
    // MultiHeadAttention
    // =========================================================================

    public static final class MultiHeadAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private MultiHeadAttention(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<MultiHeadAttention> create(long dModel, long nHeads, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MHA_NEW.invokeExact(dModel, nHeads, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new MultiHeadAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_MHA_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor qIn, Tensor kvIn, boolean isCausal) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MHA_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(qIn), NnTensorBridge.unwrap(kvIn), isCausal, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // UniversalAttention
    // =========================================================================

    public static final class UniversalAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private UniversalAttention(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<UniversalAttention> causalGqa(
                long dModel, long nHeads, long nKvHeads, float ropeTheta, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_ATTN_CAUSAL_GQA.invokeExact(
                        dModel, nHeads, nKvHeads, ropeTheta, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UniversalAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UniversalAttention> bidirectional(
                long dModel, long nHeads, boolean qkNorm, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_ATTN_BIDIRECTIONAL.invokeExact(
                        dModel, nHeads, qkNorm, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UniversalAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UniversalAttention> causalMla(
                long dModel, long nHeads, long qLoraRank, long kvLoraRank,
                long qkHeadDim, long vHeadDim, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_ATTN_CAUSAL_MLA.invokeExact(
                        dModel, nHeads, qLoraRank, kvLoraRank, qkHeadDim, vHeadDim, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UniversalAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_UNIVERSAL_ATTN_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor hidden) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_ATTN_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // SparseAttention
    // =========================================================================

    public static final class SparseAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SparseAttention(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SparseAttention> gatedMla(
                long dModel, long numQHeads, long headDim, long rotaryDim,
                long blockTokens, long topKBlocks, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPARSE_ATTN_GATED_MLA.invokeExact(
                        dModel, numQHeads, headDim, rotaryDim, blockTokens, topKBlocks, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SparseAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_SPARSE_ATTN_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPARSE_ATTN_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // KvCompressor
    // =========================================================================

    public static final class KvCompressor implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private KvCompressor(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<KvCompressor> avgPool(long window) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_AVG_POOL.invokeExact(window, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCompressor(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<KvCompressor> softmaxPool(long window, long dIdx, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_SOFTMAX_POOL.invokeExact(
                        window, dIdx, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCompressor(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<KvCompressor> fpsKmeans(
                long blockTokens, long centroidsPerBlock, long iters) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_FPS_KMEANS.invokeExact(
                        blockTokens, centroidsPerBlock, iters, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCompressor(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<KvCompressor> heavy(long window, float residualBlend) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_HEAVY.invokeExact(window, residualBlend, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCompressor(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<KvCompressor> identity() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_IDENTITY.invokeExact(out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCompressor(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_KV_COMPRESSOR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Long> ratio() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_RATIO.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> compressKeys(Tensor keys) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_COMPRESSOR_COMPRESS_KEYS.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(keys), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LinearAttention
    // =========================================================================

    public static final class LinearAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LinearAttention(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LinearAttention> create(
                String variant, long dModel, long nHeads, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment vSeg = NnTensorBridge.allocCString(arena, variant);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LINEAR_ATTN_NEW.invokeExact(
                        vSeg, dModel, nHeads, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LinearAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_LINEAR_ATTN_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<LinearAttnOutput> forward(Tensor hidden, Tensor initState) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outState = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LINEAR_ATTN_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), NnTensorBridge.unwrap(initState),
                        outY, outState);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new LinearAttnOutput(
                        NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outState.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // HybridBlock
    // =========================================================================

    public static final class HybridBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private HybridBlock(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<HybridBlock> create(
                long dModel, long nHeads, long dFf, String variant, float normEps, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment vSeg = NnTensorBridge.allocCString(arena, variant);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_HYBRID_BLOCK_NEW.invokeExact(
                        dModel, nHeads, dFf, vSeg, normEps, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new HybridBlock(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_HYBRID_BLOCK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<String> mixerKind() {
            long cap = 128L;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_HYBRID_BLOCK_MIXER_KIND.invokeExact(
                        rawHandle(), outBuf, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L) + 1L;
                    if (needed > cap) {
                        outBuf = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                        s = (int) NativeNn.SYNOP_NN_HYBRID_BLOCK_MIXER_KIND.invokeExact(
                                rawHandle(), outBuf, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readUtf8Bytes(outBuf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_HYBRID_BLOCK_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LoopedBlock
    // =========================================================================

    public static final class LoopedBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LoopedBlock(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LoopedBlock> create(
                long dModel, long dFf, long numHeads,
                long minLoops, long maxLoops,
                Float haltingThreshold, InjectionMode injectionMode, long seed) {
            boolean hasHalting = haltingThreshold != null;
            float threshVal = hasHalting ? haltingThreshold : 0.0f;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LOOPED_BLOCK_NEW.invokeExact(
                        dModel, dFf, numHeads, minLoops, maxLoops,
                        threshVal, hasHalting, injectionMode.tag(), seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LoopedBlock(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_LOOPED_BLOCK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<LoopedBlockOutput> forward(Tensor x, long overrideMaxLoops) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outLoops = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_LOOPED_BLOCK_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), overrideMaxLoops, outY, outLoops);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new LoopedBlockOutput(
                        NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                        outLoops.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
    // =========================================================================

    public record TensorPair(Tensor first, Tensor second) {}

    public static final class SwinWindowAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private SwinWindowAttention(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<SwinWindowAttention> create(
                long dModel, long nHeads, long windowSize, long shiftSize, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SWIN_WINDOW_ATTN_NEW.invokeExact(
                        dModel, nHeads, windowSize, shiftSize, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SwinWindowAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SWIN_WINDOW_ATTN_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_SWIN_WINDOW_ATTN_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class AxialAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private AxialAttention(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<AxialAttention> create(
                long dModel, long nHeads, boolean includeTimeAxis, boolean causalTime, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AXIAL_ATTN_NEW.invokeExact(
                        dModel, nHeads, includeTimeAxis, causalTime, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AxialAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward2d(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AXIAL_ATTN_FORWARD_2D.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward3d(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AXIAL_ATTN_FORWARD_3D.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_AXIAL_ATTN_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class MMDiTBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private MMDiTBlock(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<MMDiTBlock> create(
                long dModel, long dCond, long nHeads, long dFf, boolean qkNorm, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MMDIT_BLOCK_NEW.invokeExact(
                        dModel, dCond, nHeads, dFf, qkNorm, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new MMDiTBlock(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<TensorPair> forward(Tensor streamA, Tensor streamB, Tensor cond) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment oa = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment ob = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MMDIT_BLOCK_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(streamA), NnTensorBridge.unwrap(streamB),
                        NnTensorBridge.unwrap(cond), oa, ob);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TensorPair(
                                NnTensorBridge.wrap(oa.get(ValueLayout.ADDRESS, 0L)),
                                NnTensorBridge.wrap(ob.get(ValueLayout.ADDRESS, 0L))))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_MMDIT_BLOCK_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class AudioVisualSyncBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private AudioVisualSyncBlock(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<AudioVisualSyncBlock> create(
                long dModel, long nHeads, float temporalSigma, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AUDIOVISUAL_SYNC_NEW.invokeExact(
                        dModel, nHeads, temporalSigma, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AudioVisualSyncBlock(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<TensorPair> forward(Tensor video, Tensor audio) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment ov = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment oa = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AUDIOVISUAL_SYNC_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(video), NnTensorBridge.unwrap(audio), ov, oa);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TensorPair(
                                NnTensorBridge.wrap(ov.get(ValueLayout.ADDRESS, 0L)),
                                NnTensorBridge.wrap(oa.get(ValueLayout.ADDRESS, 0L))))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_AUDIOVISUAL_SYNC_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class CausalConv3d implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private CausalConv3d(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<CausalConv3d> create(
                long inChannels, long outChannels, long kt, long kh, long kw,
                long st, long sh, long sw, long padH, long padW, boolean withBias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_CAUSAL_CONV3D_NEW.invokeExact(
                        inChannels, outChannels, kt, kh, kw, st, sh, sw, padH, padW, withBias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new CausalConv3d(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_CAUSAL_CONV3D_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_CAUSAL_CONV3D_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class ConvTranspose1d implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private ConvTranspose1d(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<ConvTranspose1d> create(
                long inChannels, long outChannels, long kernelSize, long stride,
                long padding, long outputPadding, boolean withBias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_CONV_TRANSPOSE1D_NEW.invokeExact(
                        inChannels, outChannels, kernelSize, stride, padding, outputPadding, withBias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ConvTranspose1d(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_CONV_TRANSPOSE1D_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_CONV_TRANSPOSE1D_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class SnakeActivation implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private SnakeActivation(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<SnakeActivation> create(long channels) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SNAKE_ACTIVATION_NEW.invokeExact(channels, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SnakeActivation(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SNAKE_ACTIVATION_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_SNAKE_ACTIVATION_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class TriangleAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private TriangleAttention(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<TriangleAttention> create(
                long cZ, long cHidden, long nHeads, boolean endingNode, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TRIANGLE_ATTN_NEW.invokeExact(
                        cZ, cHidden, nHeads, endingNode, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TriangleAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor z) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TRIANGLE_ATTN_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(z), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_TRIANGLE_ATTN_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class TriangleMultiplicativeUpdate implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private TriangleMultiplicativeUpdate(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<TriangleMultiplicativeUpdate> create(
                long cZ, long cHidden, boolean incoming, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TRIANGLE_MULT_NEW.invokeExact(
                        cZ, cHidden, incoming, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TriangleMultiplicativeUpdate(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor z) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TRIANGLE_MULT_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(z), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_TRIANGLE_MULT_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }

    public static final class InvariantPointAttention implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;
        private InvariantPointAttention(MemorySegment h) { this.handle = new AtomicReference<>(h); }
        public static SynopResult<InvariantPointAttention> create(
                long cS, long cZ, long cHidden, long nHeads, long nQkPoints, long nVPoints, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_IPA_NEW.invokeExact(
                        cS, cZ, cHidden, nHeads, nQkPoints, nVPoints, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new InvariantPointAttention(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        public SynopResult<Tensor> forward(Tensor s, Tensor z, Tensor quats, Tensor trans) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int st = (int) NativeNn.SYNOP_NN_IPA_FORWARD.invokeExact(
                        handle.get(), NnTensorBridge.unwrap(s), NnTensorBridge.unwrap(z),
                        NnTensorBridge.unwrap(quats), NnTensorBridge.unwrap(trans), out);
                return st == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(st);
            } catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
        }
        @Override public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try { NativeNn.SYNOP_NN_IPA_FREE.invokeExact(h); }
                catch (Throwable t) { throw NativeCore.wrapThrowable(t); }
            }
        }
    }
}
