package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnOutputs.AttnResidualOutput;
import rs.synop.nn.NnOutputs.RaonDetailedProjection;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 2 of {@code synop_c_nn.h}: Residual highways &amp; Birkhoff polytope projectors
 * (Raon-Helmert, Sinkhorn, Hyper/Gated/mHC ResidualConn, and AttnResidual).
 */
public final class ResidualHighways {
    private ResidualHighways() {}

    // =========================================================================
    // RaonProjector
    // =========================================================================

    public static final class RaonProjector implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private RaonProjector(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<RaonProjector> create(long numBranches, float eta) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_NEW.invokeExact(numBranches, eta, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new RaonProjector(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_RAON_PROJECTOR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Long> paramLen() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_PARAM_LEN.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> project(float[] zParams) {
            long cap = Math.max(64L, zParams == null ? 64L : (long) zParams.length * 4L + 16L);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment zSeg = NnTensorBridge.allocFloats(arena, zParams);
                long zLen = zParams == null ? 0L : zParams.length;
                MemorySegment outMat = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_PROJECT.invokeExact(
                        rawHandle(), zSeg, zLen, outMat, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outMat = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_PROJECT.invokeExact(
                                rawHandle(), zSeg, zLen, outMat, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outMat, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<RaonDetailedProjection> projectDetailed(
                float[] zParams, Float etaOverride) {
            long cap = Math.max(64L, zParams == null ? 64L : (long) zParams.length * 4L + 16L);
            boolean hasOverride = etaOverride != null;
            float etaVal = hasOverride ? etaOverride : 0.0f;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment zSeg = NnTensorBridge.allocFloats(arena, zParams);
                long zLen = zParams == null ? 0L : zParams.length;
                MemorySegment outMat = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outMetrics = arena.allocate(NativeNn.RAON_PROJECTION_METRICS_LAYOUT);
                int s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_PROJECT_DETAILED.invokeExact(
                        rawHandle(), zSeg, zLen, etaVal, hasOverride, outMat, cap, outLen, outMetrics);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outMat = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_RAON_PROJECTOR_PROJECT_DETAILED.invokeExact(
                                rawHandle(), zSeg, zLen, etaVal, hasOverride, outMat, needed, outLen, outMetrics);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                float[] mat = NnTensorBridge.readFloatSlice(outMat, outLen.get(ValueLayout.JAVA_LONG, 0L));
                return SynopResult.ok(new RaonDetailedProjection(mat, RaonProjectionMetrics.readFrom(outMetrics)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // SinkhornProjector
    // =========================================================================

    public static final class SinkhornProjector implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SinkhornProjector(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SinkhornProjector> create(long numBranches, long iters) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SINKHORN_PROJECTOR_NEW.invokeExact(numBranches, iters, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SinkhornProjector(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SINKHORN_PROJECTOR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<float[]> project(float[] params) {
            long cap = Math.max(64L, params == null ? 64L : params.length);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment pSeg = NnTensorBridge.allocFloats(arena, params);
                long pLen = params == null ? 0L : params.length;
                MemorySegment outMat = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_SINKHORN_PROJECTOR_PROJECT.invokeExact(
                        rawHandle(), pSeg, pLen, outMat, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outMat = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_SINKHORN_PROJECTOR_PROJECT.invokeExact(
                                rawHandle(), pSeg, pLen, outMat, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outMat, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // ResidualConn
    // =========================================================================

    public static final class ResidualConn implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private ResidualConn(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<ResidualConn> standard() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_STANDARD_NEW.invokeExact(out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ResidualConn(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<ResidualConn> hyper(long numBranches, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_HYPER_NEW.invokeExact(numBranches, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ResidualConn(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<ResidualConn> gated(long dModel, long numBranches, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_GATED_NEW.invokeExact(
                        dModel, numBranches, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ResidualConn(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<ResidualConn> mhcRaon(long numBranches, float eta, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_MHC_RAON_NEW.invokeExact(
                        numBranches, eta, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ResidualConn(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<ResidualConn> mhcSinkhorn(long numBranches, long iters, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_MHC_SINKHORN_NEW.invokeExact(
                        numBranches, iters, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ResidualConn(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_RESIDUAL_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<String> name() {
            long cap = 128L;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_NAME.invokeExact(rawHandle(), outBuf, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L) + 1L;
                    if (needed > cap) {
                        outBuf = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                        s = (int) NativeNn.SYNOP_NN_RESIDUAL_NAME.invokeExact(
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

        public SynopResult<Long> numBranches() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_NUM_BRANCHES.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> applyStep(Tensor x, Tensor sublayerOut) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_APPLY_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), NnTensorBridge.unwrap(sublayerOut), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> mhcMixingMatrix() {
            long cap = 64L;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outMat = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_RESIDUAL_MHC_MIXING_MATRIX.invokeExact(
                        rawHandle(), outMat, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outMat = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_RESIDUAL_MHC_MIXING_MATRIX.invokeExact(
                                rawHandle(), outMat, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outMat, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // AttnResidual
    // =========================================================================

    public static final class AttnResidual implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private AttnResidual(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<AttnResidual> full(long dModel, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ATTN_RESIDUAL_FULL_NEW.invokeExact(dModel, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AttnResidual(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<AttnResidual> block(long dModel, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ATTN_RESIDUAL_BLOCK_NEW.invokeExact(dModel, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AttnResidual(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_ATTN_RESIDUAL_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<AttnResidualOutput> attend(Tensor[] candidates) {
            long count = candidates == null ? 0L : candidates.length;
            long wCap = Math.max(16L, count * 64L);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment ptrs = NnTensorBridge.allocTensorPointerArray(arena, candidates);
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outW = arena.allocate(ValueLayout.JAVA_FLOAT, wCap);
                MemorySegment outWLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_ATTN_RESIDUAL_ATTEND.invokeExact(
                        rawHandle(), ptrs, count, outY, outW, wCap, outWLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outWLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > wCap) {
                        outW = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_ATTN_RESIDUAL_ATTEND.invokeExact(
                                rawHandle(), ptrs, count, outY, outW, needed, outWLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                Tensor y = NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L));
                float[] w = NnTensorBridge.readFloatSlice(outW, outWLen.get(ValueLayout.JAVA_LONG, 0L));
                return SynopResult.ok(new AttnResidualOutput(y, w));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
