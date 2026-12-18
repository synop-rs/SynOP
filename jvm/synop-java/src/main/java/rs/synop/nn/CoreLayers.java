package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.Activation;
import rs.synop.nn.NnEnums.PadMode;
import rs.synop.nn.NnEnums.UpsampleMode;
import rs.synop.nn.NnOutputs.LinearDims;
import rs.synop.nn.NnOutputs.RunningNormTensors;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 1 of {@code synop_c_nn.h}: Core layers, UnaryModule factories, Sequential,
 * RunningNormStats, and PortFusion.
 */
public final class CoreLayers {
    private CoreLayers() {}

    // =========================================================================
    // Linear
    // =========================================================================

    public static final class Linear implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Linear(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Linear> create(long inFeatures, long outFeatures, boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_NEW.invokeExact(
                        inFeatures, outFeatures, bias, seed, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new Linear(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_LINEAR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<LinearDims> dims() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outIn = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outOut = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_DIMS.invokeExact(rawHandle(), outIn, outOut);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new LinearDims(
                        outIn.get(ValueLayout.JAVA_LONG, 0L),
                        outOut.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> weight() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_WEIGHT.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Optional<Tensor>> bias() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment hasBias = arena.allocate(ValueLayout.JAVA_BOOLEAN);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_BIAS.invokeExact(rawHandle(), out, hasBias);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                if (!hasBias.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                    return SynopResult.ok(Optional.empty());
                }
                return SynopResult.ok(Optional.ofNullable(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> setWeight(Tensor weight) {
            try {
                int status = (int) NativeNn.SYNOP_NN_LINEAR_SET_WEIGHT.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(weight));
                return status == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(status);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Void> setBias(Tensor bias) {
            try {
                int status = (int) NativeNn.SYNOP_NN_LINEAR_SET_BIAS.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(bias));
                return status == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(status);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Linear> quantizeBlock(String scheme) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment schemeSeg = NnTensorBridge.allocCString(arena, scheme);
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_LINEAR_QUANTIZE_BLOCK.invokeExact(
                        rawHandle(), schemeSeg, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new Linear(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Embedding
    // =========================================================================

    public static final class Embedding implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Embedding(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Embedding> create(long vocabSize, long dModel, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_EMBEDDING_NEW.invokeExact(vocabSize, dModel, seed, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new Embedding(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_EMBEDDING_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> weight() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_EMBEDDING_WEIGHT.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> forward(int[] tokenIds) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIds);
                long len = tokenIds == null ? 0L : tokenIds.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_EMBEDDING_FORWARD.invokeExact(
                        rawHandle(), idsSeg, len, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // RmsNorm
    // =========================================================================

    public static final class RmsNorm implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private RmsNorm(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<RmsNorm> create(long dModel, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_RMSNORM_NEW.invokeExact(dModel, eps, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new RmsNorm(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_RMSNORM_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> weight() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_RMSNORM_WEIGHT.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Float> eps() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
                int status = (int) NativeNn.SYNOP_NN_RMSNORM_EPS.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_RMSNORM_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // UnaryModule (28 factories + forward + paramCount + free)
    // =========================================================================

    public static final class UnaryModule implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private UnaryModule(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public boolean isValid() {
            return !handle.get().equals(MemorySegment.NULL);
        }

        public MemorySegment rawHandle() {
            return handle.get();
        }

        MemorySegment takeHandle() {
            return handle.getAndSet(MemorySegment.NULL);
        }

        void restoreHandle(MemorySegment raw) {
            handle.set(raw);
        }

        @Override
        public void close() {
            MemorySegment h = handle.getAndSet(MemorySegment.NULL);
            if (!h.equals(MemorySegment.NULL)) {
                try {
                    NativeNn.SYNOP_NN_UNARY_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_UNARY_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> paramCount() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeNn.SYNOP_NN_UNARY_PARAM_COUNT.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> linear(
                long inFeatures, long outFeatures, boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_LINEAR.invokeExact(
                        inFeatures, outFeatures, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> rmsNorm(long dModel, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_RMSNORM.invokeExact(dModel, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> layerNorm(long normalizedShape, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_LAYERNORM.invokeExact(normalizedShape, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> groupNorm(long numGroups, long numChannels, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_GROUPNORM.invokeExact(
                        numGroups, numChannels, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> batchNorm1d(long numFeatures, float momentum, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_BATCHNORM1D.invokeExact(
                        numFeatures, momentum, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> batchNorm2d(long numFeatures, float momentum, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_BATCHNORM2D.invokeExact(
                        numFeatures, momentum, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> instanceNorm2d(long numFeatures, float eps) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_INSTANCENORM2D.invokeExact(
                        numFeatures, eps, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> conv1d(
                long inChannels, long outChannels, long kernelSize,
                long stride, long padding, long dilation, long groups,
                boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_CONV1D.invokeExact(
                        inChannels, outChannels, kernelSize, stride, padding, dilation, groups, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> conv2d(
                long inChannels, long outChannels,
                long kH, long kW, long sH, long sW, long pH, long pW, long dH, long dW,
                long groups, boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_CONV2D.invokeExact(
                        inChannels, outChannels, kH, kW, sH, sW, pH, pW, dH, dW, groups, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> conv3d(
                long inChannels, long outChannels,
                long kD, long kH, long kW, long sD, long sH, long sW, long pD, long pH, long pW,
                boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_CONV3D.invokeExact(
                        inChannels, outChannels, kD, kH, kW, sD, sH, sW, pD, pH, pW, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> convTranspose2d(
                long inChannels, long outChannels,
                long kH, long kW, long sH, long sW, long pH, long pW,
                boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_CONV_TRANSPOSE2D.invokeExact(
                        inChannels, outChannels, kH, kW, sH, sW, pH, pW, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> maxPool2d(
                long kH, long kW, long sH, long sW, long pH, long pW) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_MAX_POOL2D.invokeExact(
                        kH, kW, sH, sW, pH, pW, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> avgPool2d(
                long kH, long kW, long sH, long sW, long pH, long pW) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_AVG_POOL2D.invokeExact(
                        kH, kW, sH, sW, pH, pW, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> adaptiveAvgPool2d(long outH, long outW) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_ADAPTIVE_AVG_POOL2D.invokeExact(outH, outW, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> upsample2d(
                long outH, long outW, UpsampleMode mode, boolean alignCorners) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_UPSAMPLE2D.invokeExact(
                        outH, outW, mode.tag(), alignCorners, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> pixelShuffle(long upscaleFactor) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_PIXEL_SHUFFLE.invokeExact(upscaleFactor, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> pixelUnshuffle(long downscaleFactor) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_PIXEL_UNSHUFFLE.invokeExact(downscaleFactor, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> pad2d(
                long left, long right, long top, long bottom, PadMode mode) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_PAD2D.invokeExact(
                        left, right, top, bottom, mode.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> dropout(float p) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_DROPOUT.invokeExact(p, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> dropout2d(float p) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_DROPOUT2D.invokeExact(p, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> dropPath(float dropProb) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_DROP_PATH.invokeExact(dropProb, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> prelu(long numParameters, float init) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_PRELU.invokeExact(numParameters, init, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> flatten(long startDim) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_FLATTEN.invokeExact(startDim, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> activation(Activation act) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_ACTIVATION.invokeExact(act.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> residualBlock(long dim, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_RESIDUAL_BLOCK.invokeExact(dim, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> ssmBlock(long dModel, long dState, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_SSM_BLOCK.invokeExact(dModel, dState, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> deformConv2d(
                long inChannels, long outChannels,
                long kH, long kW, long sH, long sW, long pH, long pW, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_DEFORM_CONV2D.invokeExact(
                        inChannels, outChannels, kH, kW, sH, sW, pH, pW, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<UnaryModule> spectralConv1d(
                long inChannels, long outChannels, long modes, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_UNARY_SPECTRAL_CONV1D.invokeExact(
                        inChannels, outChannels, modes, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new UnaryModule(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Sequential
    // =========================================================================

    public static final class Sequential implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Sequential(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Sequential> create() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_SEQUENTIAL_NEW.invokeExact(out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new Sequential(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_SEQUENTIAL_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        /** Transfers ownership of {@code layer} into this sequential container. */
        public SynopResult<Void> push(UnaryModule layer) {
            if (layer == null) {
                return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null layer");
            }
            MemorySegment taken = layer.takeHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment slot = arena.allocate(ValueLayout.ADDRESS);
                slot.set(ValueLayout.ADDRESS, 0L, taken);
                int status = (int) NativeNn.SYNOP_NN_SEQUENTIAL_PUSH.invokeExact(rawHandle(), slot);
                if (status != SynopStatus.OK.code()) {
                    MemorySegment remaining = slot.get(ValueLayout.ADDRESS, 0L);
                    if (!remaining.equals(MemorySegment.NULL)) {
                        layer.restoreHandle(remaining);
                    }
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(null);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> len() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeNn.SYNOP_NN_SEQUENTIAL_LEN.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> paramCount() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int status = (int) NativeNn.SYNOP_NN_SEQUENTIAL_PARAM_COUNT.invokeExact(rawHandle(), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_SEQUENTIAL_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // RunningNormStats
    // =========================================================================

    public static final class RunningNormStats implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private RunningNormStats(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<RunningNormStats> create(long numFeatures) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_RUNNING_NORM_STATS_NEW.invokeExact(numFeatures, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new RunningNormStats(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_RUNNING_NORM_STATS_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<RunningNormTensors> tensors() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outMean = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVar = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_RUNNING_NORM_STATS_TENSORS.invokeExact(
                        rawHandle(), outMean, outVar);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new RunningNormTensors(
                        NnTensorBridge.wrap(outMean.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVar.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // PortFusion
    // =========================================================================

    public static final class PortFusion implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private PortFusion(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<PortFusion> create(long dHidden, long dCond, long dOut, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_PORT_FUSION_NEW.invokeExact(
                        dHidden, dCond, dOut, seed, out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new PortFusion(out.get(ValueLayout.ADDRESS, 0L)));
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
                    NativeNn.SYNOP_NN_PORT_FUSION_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor hidden, Tensor cond) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int status = (int) NativeNn.SYNOP_NN_PORT_FUSION_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), NnTensorBridge.unwrap(cond), out);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
