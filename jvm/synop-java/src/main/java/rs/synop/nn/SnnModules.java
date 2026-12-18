package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.AelifPreset;
import rs.synop.nn.NnEnums.IzhikevichPreset;
import rs.synop.nn.NnEnums.ResetMode;
import rs.synop.nn.NnEnums.SurrogateKind;
import rs.synop.nn.NnOutputs.AelifStepOutput;
import rs.synop.nn.NnOutputs.AlifStepOutput;
import rs.synop.nn.NnOutputs.BitPackedOutput;
import rs.synop.nn.NnOutputs.IzhikevichState;
import rs.synop.nn.NnOutputs.LifStepOutput;
import rs.synop.nn.NnOutputs.PlifStepOutput;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 9 of {@code synop_c_nn.h}: Neuromorphic SNN modules (LIF, PLIF, ALIF, AELIF,
 * AelifBlock, Izhikevich, Spikformer, BitPackedLinear, EpropLinear, and StdpSynapse).
 */
public final class SnnModules {
    private SnnModules() {}

    // =========================================================================
    // LifNeuron
    // =========================================================================

    public static final class LifNeuron implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private LifNeuron(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<LifNeuron> create(float beta, float threshold, float surrogateAlpha) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LIF_NEW.invokeExact(beta, threshold, surrogateAlpha, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new LifNeuron(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_LIF_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<LifStepOutput> step(Tensor x, Tensor vPrev) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_LIF_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), NnTensorBridge.unwrap(vPrev),
                        outSpikes, outVNext);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new LifStepOutput(
                        NnTensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // PlifNeuron
    // =========================================================================

    public static final class PlifNeuron implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private PlifNeuron(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<PlifNeuron> create(
                long numNeurons, float initBeta, float threshold,
                SurrogateKind surrogate, float surrogateAlpha, ResetMode resetMode) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_PLIF_NEW.invokeExact(
                        numNeurons, initBeta, threshold, surrogate.tag(), surrogateAlpha, resetMode.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new PlifNeuron(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_PLIF_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<PlifStepOutput> step(Tensor x, Tensor vPrev) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVPre = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_PLIF_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x), NnTensorBridge.unwrap(vPrev),
                        outSpikes, outVNext, outVPre);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new PlifStepOutput(
                        NnTensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVPre.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> effectiveBetas(long cap) {
            long c = Math.max(16L, cap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, c);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_PLIF_EFFECTIVE_BETAS.invokeExact(
                        rawHandle(), outBuf, c, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > c) {
                        outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_PLIF_EFFECTIVE_BETAS.invokeExact(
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
    // AlifNeuron
    // =========================================================================

    public static final class AlifNeuron implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private AlifNeuron(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<AlifNeuron> create(
                float betaMem, float rhoAdapt, float baseThreshold, float betaAdapt, ResetMode resetMode) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ALIF_NEW.invokeExact(
                        betaMem, rhoAdapt, baseThreshold, betaAdapt, resetMode.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AlifNeuron(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_ALIF_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<AlifStepOutput> step(Tensor x, Tensor vPrev, Tensor aPrev) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outANext = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outThresh = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ALIF_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(x),
                        NnTensorBridge.unwrap(vPrev), NnTensorBridge.unwrap(aPrev),
                        outSpikes, outVNext, outANext, outThresh);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new AlifStepOutput(
                        NnTensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outANext.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outThresh.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // AelifNeuron
    // =========================================================================

    public static final class AelifNeuron implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private AelifNeuron(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<AelifNeuron> create(
                long numNeurons, AelifPreset preset, SurrogateKind surrogate, float surrogateAlpha) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AELIF_NEW.invokeExact(
                        numNeurons, preset.tag(), surrogate.tag(), surrogateAlpha, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AelifNeuron(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_AELIF_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<AelifStepOutput> step(Tensor current, Tensor vPrev, Tensor wPrev) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outSpikes = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVNext = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outWNext = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outVPre = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AELIF_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(current),
                        NnTensorBridge.unwrap(vPrev), NnTensorBridge.unwrap(wPrev),
                        outSpikes, outVNext, outWNext, outVPre);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new AelifStepOutput(
                        NnTensorBridge.wrap(outSpikes.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVNext.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outWNext.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outVPre.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // AelifBlock
    // =========================================================================

    public static final class AelifBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private AelifBlock(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<AelifBlock> create(
                long hiddenDim, long timeSteps, AelifPreset preset, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AELIF_BLOCK_NEW.invokeExact(
                        hiddenDim, timeSteps, preset.tag(), seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new AelifBlock(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_AELIF_BLOCK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_AELIF_BLOCK_FORWARD.invokeExact(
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
    // IzhikevichNeuron
    // =========================================================================

    public static final class IzhikevichNeuron implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private IzhikevichNeuron(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<IzhikevichNeuron> create(IzhikevichPreset preset) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_IZHIKEVICH_NEW.invokeExact(preset.tag(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new IzhikevichNeuron(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_IZHIKEVICH_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<IzhikevichState> initState(long n) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outV = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n));
                MemorySegment outU = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, n));
                int s = (int) NativeNn.SYNOP_NN_IZHIKEVICH_INIT_STATE.invokeExact(
                        rawHandle(), n, outV, outU);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new IzhikevichState(
                        NnTensorBridge.readFloatSlice(outV, n),
                        NnTensorBridge.readFloatSlice(outU, n)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        /** Updates {@code vInOut} and {@code uInOut} in-place and returns the binary spike vector. */
        public SynopResult<float[]> step(float[] iExt, float[] vInOut, float[] uInOut) {
            long len = iExt == null ? 0L : iExt.length;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment iSeg = NnTensorBridge.allocFloats(arena, iExt);
                MemorySegment vSeg = NnTensorBridge.allocFloats(arena, vInOut);
                MemorySegment uSeg = NnTensorBridge.allocFloats(arena, uInOut);
                MemorySegment outSpikes = arena.allocate(ValueLayout.JAVA_FLOAT, Math.max(1L, len));
                int s = (int) NativeNn.SYNOP_NN_IZHIKEVICH_STEP.invokeExact(
                        rawHandle(), iSeg, len, vSeg, uSeg, outSpikes);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                if (vInOut != null && vInOut.length > 0) {
                    MemorySegment.copy(vSeg, ValueLayout.JAVA_FLOAT, 0L, vInOut, 0, vInOut.length);
                }
                if (uInOut != null && uInOut.length > 0) {
                    MemorySegment.copy(uSeg, ValueLayout.JAVA_FLOAT, 0L, uInOut, 0, uInOut.length);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outSpikes, len));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // Spikformer
    // =========================================================================

    public static final class Spikformer implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private Spikformer(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<Spikformer> create(
                long hiddenSize, long numHeads, long ffnHidden, long numTimesteps,
                float beta, float threshold, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPIKFORMER_NEW.invokeExact(
                        hiddenSize, numHeads, ffnHidden, numTimesteps, beta, threshold, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new Spikformer(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_SPIKFORMER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor x) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_SPIKFORMER_FORWARD.invokeExact(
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
    // BitPackedLinear
    // =========================================================================

    public static final class BitPackedLinear implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private BitPackedLinear(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<BitPackedLinear> create(
                long inFeatures, long outFeatures, boolean bias, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_BITPACKED_LINEAR_NEW.invokeExact(
                        inFeatures, outFeatures, bias, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new BitPackedLinear(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_BITPACKED_LINEAR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<BitPackedOutput> forward(Tensor spikes) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outStats = arena.allocate(NativeNn.BIT_PACKED_STATS_LAYOUT);
                int s = (int) NativeNn.SYNOP_NN_BITPACKED_LINEAR_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(spikes), outY, outStats);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new BitPackedOutput(
                        NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)),
                        BitPackedStats.readFrom(outStats)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // EpropLinear
    // =========================================================================

    public static final class EpropLinear implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private EpropLinear(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<EpropLinear> create(
                long inFeatures, long outFeatures, float betaMem, float threshold, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_EPROP_LINEAR_NEW.invokeExact(
                        inFeatures, outFeatures, betaMem, threshold, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new EpropLinear(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_EPROP_LINEAR_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<float[]> step(float[] xPre, float[] learningSignal, long outCap) {
            long cap = Math.max(16L, outCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment xSeg = NnTensorBridge.allocFloats(arena, xPre);
                long inLen = xPre == null ? 0L : xPre.length;
                MemorySegment lsSeg = NnTensorBridge.allocFloats(arena, learningSignal);
                long lsLen = learningSignal == null ? 0L : learningSignal.length;
                MemorySegment outSpikes = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_EPROP_LINEAR_STEP.invokeExact(
                        rawHandle(), xSeg, inLen, lsSeg, lsLen, outSpikes, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outSpikes = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_EPROP_LINEAR_STEP.invokeExact(
                                rawHandle(), xSeg, inLen, lsSeg, lsLen, outSpikes, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outSpikes, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // StdpSynapse
    // =========================================================================

    public static final class StdpSynapse implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private StdpSynapse(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<StdpSynapse> create(
                long inFeatures, long outFeatures, float initWeight,
                float decayPre, float decayPost, float aPlus, float aMinus) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_STDP_SYNAPSE_NEW.invokeExact(
                        inFeatures, outFeatures, initWeight, decayPre, decayPost, aPlus, aMinus, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new StdpSynapse(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_STDP_SYNAPSE_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Void> update(float[] sPre, float[] sPost) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment preSeg = NnTensorBridge.allocFloats(arena, sPre);
                long preLen = sPre == null ? 0L : sPre.length;
                MemorySegment postSeg = NnTensorBridge.allocFloats(arena, sPost);
                long postLen = sPost == null ? 0L : sPost.length;
                int s = (int) NativeNn.SYNOP_NN_STDP_SYNAPSE_UPDATE.invokeExact(
                        rawHandle(), preSeg, preLen, postSeg, postLen);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(null)
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<float[]> copyWeight(long cap) {
            long c = Math.max(16L, cap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outW = arena.allocate(ValueLayout.JAVA_FLOAT, c);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_STDP_SYNAPSE_COPY_WEIGHT.invokeExact(
                        rawHandle(), outW, c, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > c) {
                        outW = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_STDP_SYNAPSE_COPY_WEIGHT.invokeExact(
                                rawHandle(), outW, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outW, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
