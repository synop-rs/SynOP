package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.AffinityKind;
import rs.synop.nn.NnOutputs.MoeForwardOutput;
import rs.synop.nn.NnOutputs.MoeLayerOutput;
import rs.synop.nn.NnOutputs.MoeRouteOutput;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 4 of {@code synop_c_nn.h}: UniversalMoE, MoeRouter, MoeLayer, AuxBias,
 * LatentProjector, SwiGluExpert, and SharedExpert.
 */
public final class MoeModules {
    private MoeModules() {}

    // =========================================================================
    // UniversalMoe
    // =========================================================================

    public static final class UniversalMoe implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private UniversalMoe(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<UniversalMoe> create(
                long dModel, long numRoutedExperts, long topK, long dFfnRouted,
                long numSharedExperts, long dFfnShared, long latentDim, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_MOE_NEW.invokeExact(
                        dModel, numRoutedExperts, topK, dFfnRouted,
                        numSharedExperts, dFfnShared, latentDim, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UniversalMoe(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_UNIVERSAL_MOE_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<MoeForwardOutput> forward(Tensor x, long loadsCap) {
            long cap = Math.max(16L, loadsCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outTel = arena.allocate(NativeNn.MOE_TELEMETRY_LAYOUT);
                MemorySegment outLoads = arena.allocate(ValueLayout.JAVA_INT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_UNIVERSAL_MOE_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), outY, outTel, outLoads, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outLoads = arena.allocate(ValueLayout.JAVA_INT, needed);
                        s = (int) NativeNn.SYNOP_NN_UNIVERSAL_MOE_FORWARD.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(x), outY, outTel, outLoads, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                Tensor y = NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L));
                MoeTelemetry tel = MoeTelemetry.readFrom(outTel);
                int[] loads = NnTensorBridge.readIntSlice(outLoads, outLen.get(ValueLayout.JAVA_LONG, 0L));
                return SynopResult.ok(new MoeForwardOutput(y, tel, loads));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // MoeRouter
    // =========================================================================

    public static final class MoeRouter implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private MoeRouter(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<MoeRouter> create(
                long dModel, long numExperts, long topK,
                AffinityKind affinity, boolean normTopkProb,
                float routedScalingFactor, float biasGamma, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MOE_ROUTER_NEW.invokeExact(
                        dModel, numExperts, topK, affinity.tag(), normTopkProb,
                        routedScalingFactor, biasGamma, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new MoeRouter(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_MOE_ROUTER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<MoeRouteOutput> route(Tensor x, long batchSize, long loadsCap) {
            long cap = Math.max(16L, loadsCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outTel = arena.allocate(NativeNn.MOE_TELEMETRY_LAYOUT);
                MemorySegment outLoads = arena.allocate(ValueLayout.JAVA_INT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_MOE_ROUTER_ROUTE.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), batchSize, outTel, outLoads, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outLoads = arena.allocate(ValueLayout.JAVA_INT, needed);
                        s = (int) NativeNn.SYNOP_NN_MOE_ROUTER_ROUTE.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(x), batchSize, outTel, outLoads, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                MoeTelemetry tel = MoeTelemetry.readFrom(outTel);
                int[] loads = NnTensorBridge.readIntSlice(outLoads, outLen.get(ValueLayout.JAVA_LONG, 0L));
                return SynopResult.ok(new MoeRouteOutput(tel, loads));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // MoeLayer
    // =========================================================================

    public static final class MoeLayer implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private MoeLayer(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<MoeLayer> create(long dModel, long dFf, long numExperts, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MOE_LAYER_NEW.invokeExact(
                        dModel, dFf, numExperts, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new MoeLayer(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_MOE_LAYER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<MoeLayerOutput> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outProbs = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MOE_LAYER_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), outY, outProbs);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new MoeLayerOutput(
                        NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outProbs.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // AuxBias
    // =========================================================================

    public static final class AuxBias implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private AuxBias(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<AuxBias> create(
                long numExperts, float updateRateGamma, Float biasClamp) {
            boolean hasClamp = biasClamp != null;
            float clampVal = hasClamp ? biasClamp : 0.0f;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AUX_BIAS_NEW.invokeExact(
                        numExperts, updateRateGamma, clampVal, hasClamp, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AuxBias(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_AUX_BIAS_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Void> update(int[] expertLoads) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment loadsSeg = NnTensorBridge.allocInts(arena, expertLoads);
                long len = expertLoads == null ? 0L : expertLoads.length;
                int s = (int) NativeNn.SYNOP_NN_AUX_BIAS_UPDATE.invokeExact(rawHandle(), loadsSeg, len);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> copyBiases(long cap) {
            long c = Math.max(16L, cap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, c);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_AUX_BIAS_COPY.invokeExact(rawHandle(), outBuf, c, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > c) {
                        outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_AUX_BIAS_COPY.invokeExact(
                                rawHandle(), outBuf, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outBuf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // LatentProjector
    // =========================================================================

    public static final class LatentProjector implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LatentProjector(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LatentProjector> create(
                long dModel, long dLatent, boolean useLatentNorm, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LATENT_PROJECTOR_NEW.invokeExact(
                        dModel, dLatent, useLatentNorm, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LatentProjector(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_LATENT_PROJECTOR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Float> ratio() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
                int s = (int) NativeNn.SYNOP_NN_LATENT_PROJECTOR_RATIO.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> compress(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LATENT_PROJECTOR_COMPRESS.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> expand(Tensor z) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LATENT_PROJECTOR_EXPAND.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(z), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // SwiGluExpert
    // =========================================================================

    public static final class SwiGluExpert implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SwiGluExpert(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SwiGluExpert> create(long dIo, long dFfn, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SWIGLU_EXPERT_NEW.invokeExact(dIo, dFfn, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SwiGluExpert(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SWIGLU_EXPERT_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SWIGLU_EXPERT_FORWARD.invokeExact(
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
    // SharedExpert
    // =========================================================================

    public static final class SharedExpert implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SharedExpert(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SharedExpert> create(
                long numShared, long dModel, long dFfnShared, boolean withSigmoidGate, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SHARED_EXPERT_NEW.invokeExact(
                        numShared, dModel, dFfnShared, withSigmoidGate, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SharedExpert(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SHARED_EXPERT_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SHARED_EXPERT_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
