package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnOutputs.ChunkRouteOutput;
import rs.synop.nn.NnOutputs.HNetForwardOutput;
import rs.synop.nn.NnOutputs.LstmUnrollOutput;
import rs.synop.nn.NnOutputs.NgramHasherInfo;
import rs.synop.nn.NnOutputs.TttLinearOutput;
import rs.synop.nn.NnOutputs.VoxelRulebookStats;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 6 of {@code synop_c_nn.h}: Engram memory, TokenCanon, NgramHasher, H-Net,
 * HNetRagged, DynamicChunkRouter, FNO2d, SpectralConv2d, TTT-Linear, EquivariantTp,
 * VoxelRulebook, SparseConv3d, GruCell, and LstmCell.
 */
public final class SequenceModules {
    private SequenceModules() {}

    // =========================================================================
    // Engram
    // =========================================================================

    public static final class Engram implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Engram(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Engram> create(
                long dModel, long dMem, long vocabSize,
                int[] ngramOrders, long headsPerOrder, long baseBucketsPerHead, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment ordersSeg = NnTensorBridge.allocInts(arena, ngramOrders);
                long numOrders = ngramOrders == null ? 0L : ngramOrders.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ENGRAM_NEW.invokeExact(
                        dModel, dMem, vocabSize, ordersSeg, numOrders,
                        headsPerOrder, baseBucketsPerHead, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new Engram(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_ENGRAM_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor hidden, int[] tokenIds) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIds);
                long numTokens = tokenIds == null ? 0L : tokenIds.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ENGRAM_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), idsSeg, numTokens, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // TokenCanon
    // =========================================================================

    public static final class TokenCanon implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private TokenCanon(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<TokenCanon> identity(long vocabSize) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TOKEN_CANON_IDENTITY.invokeExact(vocabSize, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TokenCanon(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<TokenCanon> fromSurfaces(String[] surfaces) {
            try (Arena arena = Arena.ofConfined()) {
                long count = surfaces == null ? 0L : surfaces.length;
                MemorySegment ptrs;
                if (surfaces == null) {
                    ptrs = MemorySegment.NULL;
                } else {
                    ptrs = arena.allocate(ValueLayout.ADDRESS, Math.max(1L, count));
                    for (int i = 0; i < surfaces.length; i++) {
                        ptrs.setAtIndex(ValueLayout.ADDRESS, i, NnTensorBridge.allocCString(arena, surfaces[i]));
                    }
                }
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TOKEN_CANON_FROM_SURFACES.invokeExact(ptrs, count, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TokenCanon(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_TOKEN_CANON_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Long> uniqueCount() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_TOKEN_CANON_UNIQUE_COUNT.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<int[]> canonicalize(int[] rawIds) {
            long len = rawIds == null ? 0L : rawIds.length;
            long cap = Math.max(1L, len);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment inSeg = NnTensorBridge.allocInts(arena, rawIds);
                MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_INT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_TOKEN_CANON_CANONICALIZE.invokeExact(
                        rawHandle(), inSeg, len, outSeg, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readIntSlice(outSeg, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // NgramHasher
    // =========================================================================

    public static final class NgramHasher implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private NgramHasher(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<NgramHasher> create(
                int[] ngramOrders, long headsPerOrder, long baseBuckets) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment ordersSeg = NnTensorBridge.allocInts(arena, ngramOrders);
                long numOrders = ngramOrders == null ? 0L : ngramOrders.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_NGRAM_HASHER_NEW.invokeExact(
                        ordersSeg, numOrders, headsPerOrder, baseBuckets, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new NgramHasher(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_NGRAM_HASHER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<NgramHasherInfo> info() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outHeads = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outEntries = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_NGRAM_HASHER_INFO.invokeExact(
                        rawHandle(), outHeads, outEntries);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new NgramHasherInfo(
                        outHeads.get(ValueLayout.JAVA_LONG, 0L),
                        outEntries.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<int[]> hashSequence(int[] canonicalIds) {
            long len = canonicalIds == null ? 0L : canonicalIds.length;
            long cap = Math.max(64L, len * 8L);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment inSeg = NnTensorBridge.allocInts(arena, canonicalIds);
                MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_INT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_NGRAM_HASHER_HASH_SEQUENCE.invokeExact(
                        rawHandle(), inSeg, len, outSeg, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outSeg = arena.allocate(ValueLayout.JAVA_INT, needed);
                        s = (int) NativeNn.SYNOP_NN_NGRAM_HASHER_HASH_SEQUENCE.invokeExact(
                                rawHandle(), inSeg, len, outSeg, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readIntSlice(outSeg, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // HNet
    // =========================================================================

    public static final class HNet implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private HNet(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<HNet> create(
                long dByte, long dMain, long nMainHeads, long nMainKvHeads,
                long dFfByte, long dFfMain, float boundaryThreshold, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_HNET_NEW.invokeExact(
                        dByte, dMain, nMainHeads, nMainKvHeads,
                        dFfByte, dFfMain, boundaryThreshold, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new HNet(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_HNET_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<HNetForwardOutput> forward(Tensor hidden, long probsCap) {
            long cap = Math.max(64L, probsCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outProbs = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_HNET_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), outY, outProbs, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outProbs = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_HNET_FORWARD.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(hidden), outY, outProbs, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                Tensor y = NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L));
                float[] probs = NnTensorBridge.readFloatSlice(outProbs, outLen.get(ValueLayout.JAVA_LONG, 0L));
                return SynopResult.ok(new HNetForwardOutput(y, probs));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // HNetRagged
    // =========================================================================

    public static final class HNetRagged implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private HNetRagged(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<HNetRagged> create(
                long dMain, long nHeads, long nKvHeads, long dFf, float normEps, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_HNET_RAGGED_NEW.invokeExact(
                        dMain, nHeads, nKvHeads, dFf, normEps, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new HNetRagged(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_HNET_RAGGED_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor packed, int[] cuSeqlens) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cuSeg = NnTensorBridge.allocInts(arena, cuSeqlens);
                long numCu = cuSeqlens == null ? 0L : cuSeqlens.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_HNET_RAGGED_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(packed), cuSeg, numCu, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // DynamicChunkRouter
    // =========================================================================

    public static final class DynamicChunkRouter implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private DynamicChunkRouter(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<DynamicChunkRouter> create(long dByte, float threshold, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_CHUNK_ROUTER_NEW.invokeExact(dByte, threshold, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DynamicChunkRouter(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_CHUNK_ROUTER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<ChunkRouteOutput> route(Tensor hidden, long cap) {
            long c = Math.max(64L, cap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outProbs = arena.allocate(ValueLayout.JAVA_FLOAT, c);
                MemorySegment outBounds = arena.allocate(ValueLayout.JAVA_BYTE, c);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_CHUNK_ROUTER_ROUTE.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), outProbs, outBounds, c, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > c) {
                        outProbs = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        outBounds = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                        s = (int) NativeNn.SYNOP_NN_CHUNK_ROUTER_ROUTE.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(hidden), outProbs, outBounds, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                long actual = outLen.get(ValueLayout.JAVA_LONG, 0L);
                return SynopResult.ok(new ChunkRouteOutput(
                        NnTensorBridge.readFloatSlice(outProbs, actual),
                        NnTensorBridge.readByteSlice(outBounds, actual)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Fno2d
    // =========================================================================

    public static final class Fno2d implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Fno2d(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Fno2d> create(
                long channels, long gridH, long gridW, long modesH, long modesW, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_FNO2D_NEW.invokeExact(
                        channels, gridH, gridW, modesH, modesW, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new Fno2d(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_FNO2D_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_FNO2D_FORWARD.invokeExact(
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
    // SpectralConv2d
    // =========================================================================

    public static final class SpectralConv2d implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SpectralConv2d(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SpectralConv2d> create(
                long cIn, long cOut, long modesH, long modesW, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPECTRAL_CONV2D_NEW.invokeExact(
                        cIn, cOut, modesH, modesW, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SpectralConv2d(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SPECTRAL_CONV2D_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPECTRAL_CONV2D_FORWARD.invokeExact(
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
    // TttLinear
    // =========================================================================

    public static final class TttLinear implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private TttLinear(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<TttLinear> create(
                long hiddenSize, long miniBatchSize, float baseLr, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TTT_LINEAR_NEW.invokeExact(
                        hiddenSize, miniBatchSize, baseLr, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TttLinear(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_TTT_LINEAR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<TttLinearOutput> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outW = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outB = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TTT_LINEAR_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), outY, outW, outB);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new TttLinearOutput(
                        NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outW.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outB.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // EquivariantTp
    // =========================================================================

    public static final class EquivariantTp implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private EquivariantTp(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<EquivariantTp> create(long inChannels, long outChannels, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_EQUIVARIANT_TP_NEW.invokeExact(
                        inChannels, outChannels, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new EquivariantTp(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_EQUIVARIANT_TP_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x, Tensor coords) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_EQUIVARIANT_TP_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), NnTensorBridge.unwrap(coords), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // VoxelRulebook
    // =========================================================================

    public static final class VoxelRulebook implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private VoxelRulebook(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<VoxelRulebook> build(
                int[] coordsFlat4, long numVoxels, long kD, long kH, long kW) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cSeg = NnTensorBridge.allocInts(arena, coordsFlat4);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_VOXEL_RULEBOOK_BUILD.invokeExact(
                        cSeg, numVoxels, kD, kH, kW, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new VoxelRulebook(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_VOXEL_RULEBOOK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<VoxelRulebookStats> stats() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outActive = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outRules = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_VOXEL_RULEBOOK_STATS.invokeExact(
                        rawHandle(), outActive, outRules);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new VoxelRulebookStats(
                        outActive.get(ValueLayout.JAVA_LONG, 0L),
                        outRules.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // SparseConv3d
    // =========================================================================

    public static final class SparseConv3d implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SparseConv3d(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SparseConv3d> create(
                long inChannels, long outChannels, long kD, long kH, long kW,
                boolean withBias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPARSE_CONV3D_NEW.invokeExact(
                        inChannels, outChannels, kD, kH, kW, withBias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SparseConv3d(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SPARSE_CONV3D_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor feats, VoxelRulebook rulebook) {
            MemorySegment rbH = rulebook == null ? MemorySegment.NULL : rulebook.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPARSE_CONV3D_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(feats), rbH, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // GruCell
    // =========================================================================

    public static final class GruCell implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private GruCell(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<GruCell> create(long inputSize, long hiddenSize, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRU_CELL_NEW.invokeExact(
                        inputSize, hiddenSize, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new GruCell(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_GRU_CELL_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> unroll(Tensor[] xs, Tensor h0) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment xsPtrs = NnTensorBridge.allocTensorPointerArray(arena, xs);
                long steps = xs == null ? 0L : xs.length;
                MemorySegment outHn = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_GRU_CELL_UNROLL.invokeExact(
                        rawHandle(), xsPtrs, steps, NnTensorBridge.unwrap(h0), outHn);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(outHn.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LstmCell
    // =========================================================================

    public static final class LstmCell implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LstmCell(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LstmCell> create(long inputSize, long hiddenSize, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LSTM_CELL_NEW.invokeExact(
                        inputSize, hiddenSize, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LstmCell(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_LSTM_CELL_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<LstmUnrollOutput> unroll(Tensor[] xs, Tensor h0, Tensor c0) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment xsPtrs = NnTensorBridge.allocTensorPointerArray(arena, xs);
                long steps = xs == null ? 0L : xs.length;
                MemorySegment outHn = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outCn = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LSTM_CELL_UNROLL.invokeExact(
                        rawHandle(), xsPtrs, steps,
                        NnTensorBridge.unwrap(h0), NnTensorBridge.unwrap(c0), outHn, outCn);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new LstmUnrollOutput(
                        NnTensorBridge.wrap(outHn.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outCn.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
