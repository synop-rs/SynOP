package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnOutputs.KvCacheInfo;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 5 of {@code synop_c_nn.h}: KvCache, LlamaBlock, LlamaModel (LlamaForCausalLM),
 * QuantizedLinearQ40, and QuantizedLlama.
 */
public final class LlamaModels {
    private LlamaModels() {}

    // =========================================================================
    // KvCache
    // =========================================================================

    public static final class KvCache implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private KvCache(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<KvCache> create(
                long nLayers, long batchSize, long nKvHeads, long maxSeqLen, long headDim) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_KV_CACHE_NEW.invokeExact(
                        nLayers, batchSize, nKvHeads, maxSeqLen, headDim, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new KvCache(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_KV_CACHE_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<KvCacheInfo> info() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outSeq = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outMax = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outLayers = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_KV_CACHE_INFO.invokeExact(
                        rawHandle(), outSeq, outMax, outLayers);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new KvCacheInfo(
                        outSeq.get(ValueLayout.JAVA_LONG, 0L),
                        outMax.get(ValueLayout.JAVA_LONG, 0L),
                        outLayers.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> reset() {
            try {
                int s = (int) NativeNn.SYNOP_NN_KV_CACHE_RESET.invokeExact(rawHandle());
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LlamaBlock
    // =========================================================================

    public static final class LlamaBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LlamaBlock(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LlamaBlock> create(LlamaConfig cfg, long seed) {
            if (cfg == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null LlamaConfig");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cfgSeg = arena.allocate(NativeNn.LLAMA_CONFIG_LAYOUT);
                cfg.writeTo(cfgSeg);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_BLOCK_NEW.invokeExact(cfgSeg, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LlamaBlock(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_LLAMA_BLOCK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_BLOCK_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> numParams() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_BLOCK_NUM_PARAMS.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LlamaModel (LlamaForCausalLM)
    // =========================================================================

    public static final class LlamaModel implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LlamaModel(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LlamaModel> create(LlamaConfig cfg, long seed) {
            if (cfg == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null LlamaConfig");
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cfgSeg = arena.allocate(NativeNn.LLAMA_CONFIG_LAYOUT);
                cfg.writeTo(cfgSeg);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_NEW.invokeExact(cfgSeg, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LlamaModel(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_LLAMA_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(int[] tokenIds, long batch, long seqLen) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIds);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_FORWARD.invokeExact(
                        rawHandle(), idsSeg, batch, seqLen, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> prefill(int[] tokenIds, long batch, long seqLen, KvCache cache) {
            MemorySegment cacheH = cache == null ? MemorySegment.NULL : cache.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIds);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_PREFILL.invokeExact(
                        rawHandle(), idsSeg, batch, seqLen, cacheH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> decodeStep(int[] nextTokenIds, long batch, KvCache cache) {
            MemorySegment cacheH = cache == null ? MemorySegment.NULL : cache.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, nextTokenIds);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_DECODE_STEP.invokeExact(
                        rawHandle(), idsSeg, batch, cacheH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Double> forwardBackwardLoss(
                int[] tokenIds, int[] targets, long batch, long seqLen) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIds);
                MemorySegment tgtSeg = NnTensorBridge.allocInts(arena, targets);
                MemorySegment outLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_FORWARD_BACKWARD_LOSS.invokeExact(
                        rawHandle(), idsSeg, tgtSeg, batch, seqLen, outLoss);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(outLoss.get(ValueLayout.JAVA_DOUBLE, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> saveSafetensors(String path) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment pSeg = NnTensorBridge.allocCString(arena, path);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_SAVE_SAFETENSORS.invokeExact(rawHandle(), pSeg);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> loadSafetensors(String path) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment pSeg = NnTensorBridge.allocCString(arena, path);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_LOAD_SAFETENSORS.invokeExact(rawHandle(), pSeg);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> exportGgufQ40(String path) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment pSeg = NnTensorBridge.allocCString(arena, path);
                int s = (int) NativeNn.SYNOP_NN_LLAMA_EXPORT_GGUF_Q4_0.invokeExact(rawHandle(), pSeg);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // QuantizedLinearQ40
    // =========================================================================

    public static final class QuantizedLinearQ40 implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private QuantizedLinearQ40(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<QuantizedLinearQ40> fromF32(
                float[] weights, long outFeatures, long inFeatures) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment wSeg = NnTensorBridge.allocFloats(arena, weights);
                long len = weights == null ? 0L : weights.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FROM_F32.invokeExact(
                        wSeg, len, outFeatures, inFeatures, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new QuantizedLinearQ40(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LINEAR_Q4_0_FORWARD.invokeExact(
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
    // QuantizedLlama
    // =========================================================================

    public static final class QuantizedLlama implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private QuantizedLlama(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<QuantizedLlama> loadGgufMmap(String path) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment pSeg = NnTensorBridge.allocCString(arena, path);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LLAMA_LOAD_GGUF_MMAP.invokeExact(pSeg, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new QuantizedLlama(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_QUANTIZED_LLAMA_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor tokens) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LLAMA_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(tokens), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> prefill(Tensor prompt, KvCache cache) {
            MemorySegment cacheH = cache == null ? MemorySegment.NULL : cache.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LLAMA_PREFILL.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(prompt), cacheH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> decodeStep(Tensor nextTokens, KvCache cache) {
            MemorySegment cacheH = cache == null ? MemorySegment.NULL : cache.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_QUANTIZED_LLAMA_DECODE_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(nextTokens), cacheH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
