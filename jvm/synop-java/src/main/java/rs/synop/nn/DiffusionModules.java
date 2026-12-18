package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnOutputs.DiscreteCorruptOutput;
import rs.synop.nn.NnOutputs.DrafterProposal;
import rs.synop.nn.NnOutputs.MtpTrainingLoss;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 7 of {@code synop_c_nn.h}: NoiseFlowScheduler, DiTBlock, DiscreteDiffusion,
 * SpeculativeDrafter (MTP/DFlash/DSpark), MtpDepthHead, and VerifyScheduler.
 */
public final class DiffusionModules {
    private DiffusionModules() {}

    // =========================================================================
    // NoiseFlowScheduler
    // =========================================================================

    public static final class NoiseFlowScheduler implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private NoiseFlowScheduler(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<NoiseFlowScheduler> rectifiedFlow(float shift) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_RECTIFIED_FLOW.invokeExact(shift, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new NoiseFlowScheduler(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<NoiseFlowScheduler> ddimDefault(long numTrainSteps, float eta) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_DDIM_DEFAULT.invokeExact(
                        numTrainSteps, eta, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new NoiseFlowScheduler(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_NOISE_FLOW_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<float[]> timesteps(long numInferenceSteps) {
            long cap = Math.max(16L, numInferenceSteps + 2L);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outTs = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_TIMESTEPS.invokeExact(
                        rawHandle(), numInferenceSteps, outTs, cap, outLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outTs = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_TIMESTEPS.invokeExact(
                                rawHandle(), numInferenceSteps, outTs, needed, outLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(NnTensorBridge.readFloatSlice(outTs, outLen.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> addNoise(Tensor cleanX0, Tensor noise, float tNorm) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_ADD_NOISE.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(cleanX0), NnTensorBridge.unwrap(noise),
                        tNorm, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Tensor> step(
                Tensor modelOutput, float tCurr, float tNext, Tensor xT,
                DiffusionStepConfig optCfg, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cfgSeg;
                if (optCfg == null) {
                    cfgSeg = MemorySegment.NULL;
                } else {
                    cfgSeg = arena.allocate(NativeNn.DIFFUSION_STEP_CONFIG_LAYOUT);
                    optCfg.writeTo(cfgSeg);
                }
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_NOISE_FLOW_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(modelOutput), tCurr, tNext,
                        NnTensorBridge.unwrap(xT), cfgSeg, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // DiTBlock
    // =========================================================================

    public static final class DiTBlock implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private DiTBlock(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<DiTBlock> create(
                long dModel, long dCond, long nHeads, long dFf, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DIT_BLOCK_NEW.invokeExact(
                        dModel, dCond, nHeads, dFf, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DiTBlock(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_DIT_BLOCK_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor hidden, Tensor cond) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DIT_BLOCK_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hidden), NnTensorBridge.unwrap(cond), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // DiscreteDiffusion
    // =========================================================================

    public static final class DiscreteDiffusion implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private DiscreteDiffusion(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<DiscreteDiffusion> llada(long vocabSize, int maskTokenId) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_LLADA.invokeExact(
                        vocabSize, maskTokenId, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DiscreteDiffusion(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<DiscreteDiffusion> gemma(
                long vocabSize, int maskTokenId, long blockSize) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_GEMMA.invokeExact(
                        vocabSize, maskTokenId, blockSize, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DiscreteDiffusion(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<DiscreteDiffusion> tidar(long vocabSize, int maskTokenId) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_TIDAR.invokeExact(
                        vocabSize, maskTokenId, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DiscreteDiffusion(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<DiscreteCorruptOutput> corrupt(
                int[] cleanIds, long promptLen, float t, long seed) {
            long len = cleanIds == null ? 0L : cleanIds.length;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment inSeg = NnTensorBridge.allocInts(arena, cleanIds);
                MemorySegment outCorrupted = arena.allocate(ValueLayout.JAVA_INT, Math.max(1L, len));
                MemorySegment outFlags = arena.allocate(ValueLayout.JAVA_BYTE, Math.max(1L, len));
                int s = (int) NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_CORRUPT.invokeExact(
                        rawHandle(), inSeg, len, promptLen, t, seed, outCorrupted, outFlags);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new DiscreteCorruptOutput(
                        NnTensorBridge.readIntSlice(outCorrupted, len),
                        NnTensorBridge.readByteSlice(outFlags, len)));
            } catch (Throwable ex) {
                throw NativeCore.wrapThrowable(ex);
            }
        }

        public SynopResult<MaskedDiffusionElbo> elboLoss(
                Tensor logits, int[] cleanIdsFlat, byte[] maskFlagsFlat,
                long batch, long seqLen, float t) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cleanSeg = NnTensorBridge.allocInts(arena, cleanIdsFlat);
                MemorySegment flagsSeg = NnTensorBridge.allocBytes(arena, maskFlagsFlat);
                MemorySegment outElbo = arena.allocate(NativeNn.MASKED_DIFFUSION_ELBO_LAYOUT);
                int s = (int) NativeNn.SYNOP_NN_DISCRETE_DIFFUSION_ELBO_LOSS.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(logits), cleanSeg, flagsSeg,
                        batch, seqLen, t, outElbo);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(MaskedDiffusionElbo.readFrom(outElbo));
            } catch (Throwable ex) {
                throw NativeCore.wrapThrowable(ex);
            }
        }
    }

    // =========================================================================
    // SpeculativeDrafter (MTP Chain, DFlash, DSpark)
    // =========================================================================

    public static final class SpeculativeDrafter implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private SpeculativeDrafter(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<SpeculativeDrafter> mtpChain(
                long vocabSize, long dModel, long depth, float lossWeight, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DRAFTER_MTP_CHAIN_NEW.invokeExact(
                        vocabSize, dModel, depth, lossWeight, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SpeculativeDrafter(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<SpeculativeDrafter> dflash(
                long vocabSize, long dModel, long blockLen, long numInjectedLayers, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DRAFTER_DFLASH_NEW.invokeExact(
                        vocabSize, dModel, blockLen, numInjectedLayers, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SpeculativeDrafter(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public static SynopResult<SpeculativeDrafter> dspark(
                long vocabSize, long dModel, long lowRank, long maxSteps, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DRAFTER_DSPARK_NEW.invokeExact(
                        vocabSize, dModel, lowRank, maxSteps, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new SpeculativeDrafter(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_DRAFTER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<DrafterProposal> propose(
                Tensor lastHidden, int[] anchorTokens, long batch, long draftLen) {
            long cap = Math.max(16L, batch * draftLen);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment anchorSeg = NnTensorBridge.allocInts(arena, anchorTokens);
                MemorySegment outToks = arena.allocate(ValueLayout.JAVA_INT, cap);
                MemorySegment outConf = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outTotal = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outFwd = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_DRAFTER_PROPOSE.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(lastHidden), anchorSeg,
                        batch, draftLen, outToks, outConf, cap, outTotal, outFwd);
                if (s != SynopStatus.OK.code()) {
                    long needed = outTotal.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outToks = arena.allocate(ValueLayout.JAVA_INT, needed);
                        outConf = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_DRAFTER_PROPOSE.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(lastHidden), anchorSeg,
                                batch, draftLen, outToks, outConf, needed, outTotal, outFwd);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                long total = outTotal.get(ValueLayout.JAVA_LONG, 0L);
                return SynopResult.ok(new DrafterProposal(
                        NnTensorBridge.readIntSlice(outToks, total),
                        NnTensorBridge.readFloatSlice(outConf, total),
                        total,
                        outFwd.get(ValueLayout.JAVA_LONG, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<MtpTrainingLoss> mtpTrainingLoss(
                Tensor hSeq, int[] tokenIdsFlat, long batch, long seqLen, long depthCap) {
            long cap = Math.max(16L, depthCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment idsSeg = NnTensorBridge.allocInts(arena, tokenIdsFlat);
                MemorySegment outTotalLoss = arena.allocate(ValueLayout.JAVA_DOUBLE);
                MemorySegment outDepthLosses = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
                MemorySegment outDepthLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_DRAFTER_MTP_TRAINING_LOSS.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hSeq), idsSeg, batch, seqLen,
                        outTotalLoss, outDepthLosses, cap, outDepthLen);
                if (s != SynopStatus.OK.code()) {
                    long needed = outDepthLen.get(ValueLayout.JAVA_LONG, 0L);
                    if (needed > cap) {
                        outDepthLosses = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                        s = (int) NativeNn.SYNOP_NN_DRAFTER_MTP_TRAINING_LOSS.invokeExact(
                                rawHandle(), NnTensorBridge.unwrap(hSeq), idsSeg, batch, seqLen,
                                outTotalLoss, outDepthLosses, needed, outDepthLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new MtpTrainingLoss(
                        outTotalLoss.get(ValueLayout.JAVA_DOUBLE, 0L),
                        NnTensorBridge.readFloatSlice(outDepthLosses, outDepthLen.get(ValueLayout.JAVA_LONG, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // MtpDepthHead
    // =========================================================================

    public static final class MtpDepthHead implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private MtpDepthHead(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<MtpDepthHead> create(long dModel, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MTP_DEPTH_HEAD_NEW.invokeExact(dModel, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new MtpDepthHead(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_MTP_DEPTH_HEAD_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> step(Tensor hPrev, Tensor tokEmb) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_MTP_DEPTH_HEAD_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(hPrev), NnTensorBridge.unwrap(tokEmb), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // VerifyScheduler
    // =========================================================================

    public static final class VerifyScheduler implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private VerifyScheduler(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<VerifyScheduler> create(
                long minLen, long maxLen, float survivalStopThreshold) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_VERIFY_SCHEDULER_NEW.invokeExact(
                        minLen, maxLen, survivalStopThreshold, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new VerifyScheduler(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_VERIFY_SCHEDULER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Boolean> shouldStop(float[] stepConfidences) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment confSeg = NnTensorBridge.allocFloats(arena, stepConfidences);
                long len = stepConfidences == null ? 0L : stepConfidences.length;
                MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
                int s = (int) NativeNn.SYNOP_NN_VERIFY_SCHEDULER_SHOULD_STOP.invokeExact(
                        rawHandle(), confSeg, len, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<Long> chooseLen(float[] stepConfidences) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment confSeg = NnTensorBridge.allocFloats(arena, stepConfidences);
                long len = stepConfidences == null ? 0L : stepConfidences.length;
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_VERIFY_SCHEDULER_CHOOSE_LEN.invokeExact(
                        rawHandle(), confSeg, len, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
