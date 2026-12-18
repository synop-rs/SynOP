package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.nn.NnEnums.ActionHeadMode;
import rs.synop.nn.NnEnums.SamplerKind;
import rs.synop.nn.NnOutputs.ActionDynamicsOutput;
import rs.synop.nn.NnOutputs.DataLoaderBatch;
import rs.synop.nn.NnOutputs.DatasetSample;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Section 10 of {@code synop_c_nn.h}: Embodied World Models (ActionDynamics, ActionHead)
 * and TensorDataset / DataLoader.
 */
public final class EmbodiedData {
    private EmbodiedData() {}

    // =========================================================================
    // ActionDynamics
    // =========================================================================

    public static final class ActionDynamics implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private ActionDynamics(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<ActionDynamics> create(
                long dLatent, long dAction, long dCond, long nHeads, long dFf,
                boolean withRewardHead, long seed) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ACTION_DYNAMICS_NEW.invokeExact(
                        dLatent, dAction, dCond, nHeads, dFf, withRewardHead, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ActionDynamics(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_ACTION_DYNAMICS_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<ActionDynamicsOutput> step(Tensor latent, Tensor action) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outNextZ = arena.allocate(ValueLayout.ADDRESS);
                MemorySegment outReward = arena.allocate(ValueLayout.ADDRESS);
                outReward.set(ValueLayout.ADDRESS, 0L, MemorySegment.NULL);
                int s = (int) NativeNn.SYNOP_NN_ACTION_DYNAMICS_STEP.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(latent), NnTensorBridge.unwrap(action),
                        outNextZ, outReward);
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new ActionDynamicsOutput(
                        NnTensorBridge.wrap(outNextZ.get(ValueLayout.ADDRESS, 0L)),
                        NnTensorBridge.wrap(outReward.get(ValueLayout.ADDRESS, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // ActionHead
    // =========================================================================

    public static final class ActionHead implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private ActionHead(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<ActionHead> create(
                long dCond, long dHidden, long horizon, long actionDim,
                ActionHeadMode mode, float limit, Float maxDelta, long seed) {
            boolean hasMaxDelta = maxDelta != null;
            float maxDeltaVal = hasMaxDelta ? maxDelta : 0.0f;
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ACTION_HEAD_NEW.invokeExact(
                        dCond, dHidden, horizon, actionDim, mode.tag(),
                        limit, maxDeltaVal, hasMaxDelta, seed, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new ActionHead(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_ACTION_HEAD_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Tensor> forward(Tensor cond) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_ACTION_HEAD_FORWARD.invokeExact(
                        rawHandle(), NnTensorBridge.unwrap(cond), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(NnTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // TensorDataset
    // =========================================================================

    public static final class TensorDataset implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private TensorDataset(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<TensorDataset> create(
                float[] features, float[] targets, long featDim, long tgtDim) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment fSeg = NnTensorBridge.allocFloats(arena, features);
                long fLen = features == null ? 0L : features.length;
                MemorySegment tSeg = NnTensorBridge.allocFloats(arena, targets);
                long tLen = targets == null ? 0L : targets.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_TENSOR_DATASET_NEW.invokeExact(
                        fSeg, fLen, tSeg, tLen, featDim, tgtDim, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new TensorDataset(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_TENSOR_DATASET_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Long> len() {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_TENSOR_DATASET_LEN.invokeExact(rawHandle(), out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<DatasetSample> get(long index, long featCap, long tgtCap) {
            long fc = Math.max(16L, featCap);
            long tc = Math.max(16L, tgtCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outF = arena.allocate(ValueLayout.JAVA_FLOAT, fc);
                MemorySegment outFLen = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outT = arena.allocate(ValueLayout.JAVA_FLOAT, tc);
                MemorySegment outTLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_TENSOR_DATASET_GET.invokeExact(
                        rawHandle(), index, outF, fc, outFLen, outT, tc, outTLen);
                if (s != SynopStatus.OK.code()) {
                    long nf = Math.max(fc, outFLen.get(ValueLayout.JAVA_LONG, 0L));
                    long nt = Math.max(tc, outTLen.get(ValueLayout.JAVA_LONG, 0L));
                    if (nf > fc || nt > tc) {
                        outF = arena.allocate(ValueLayout.JAVA_FLOAT, nf);
                        outT = arena.allocate(ValueLayout.JAVA_FLOAT, nt);
                        s = (int) NativeNn.SYNOP_NN_TENSOR_DATASET_GET.invokeExact(
                                rawHandle(), index, outF, nf, outFLen, outT, nt, outTLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new DatasetSample(
                        NnTensorBridge.readFloatSlice(outF, outFLen.get(ValueLayout.JAVA_LONG, 0L)),
                        NnTensorBridge.readFloatSlice(outT, outTLen.get(ValueLayout.JAVA_LONG, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    // =========================================================================
    // DataLoader
    // =========================================================================

    public static final class DataLoader implements AutoCloseable {
        private final AtomicReference<MemorySegment> handle;

        private DataLoader(MemorySegment rawHandle) {
            this.handle = new AtomicReference<>(rawHandle);
        }

        public static SynopResult<DataLoader> create(
                TensorDataset dataset, long batchSize, SamplerKind sampler, long seed,
                double[] weights, long numSamples, boolean dropLast, long prefetchFactor) {
            MemorySegment dsH = dataset == null ? MemorySegment.NULL : dataset.rawHandle();
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment wSeg = NnTensorBridge.allocDoubles(arena, weights);
                long wLen = weights == null ? 0L : weights.length;
                MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
                int s = (int) NativeNn.SYNOP_NN_DATA_LOADER_NEW.invokeExact(
                        dsH, batchSize, sampler.tag(), seed, wSeg, wLen, numSamples,
                        dropLast, prefetchFactor, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(new DataLoader(out.get(ValueLayout.ADDRESS, 0L)))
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
                    NativeNn.SYNOP_NN_DATA_LOADER_FREE.invokeExact(h);
                } catch (Throwable t) {
                    throw NativeCore.wrapThrowable(t);
                }
            }
        }

        public SynopResult<Long> countBatches(long epoch, long startBatchIdx) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_DATA_LOADER_COUNT_BATCHES.invokeExact(
                        rawHandle(), epoch, startBatchIdx, out);
                return s == SynopStatus.OK.code()
                        ? SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L))
                        : SynopResult.fromNativeError(s);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public SynopResult<DataLoaderBatch> collectBatch(
                long epoch, long batchIdx, long featCap, long tgtCap) {
            long fc = Math.max(16L, featCap);
            long tc = Math.max(16L, tgtCap);
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outBs = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outF = arena.allocate(ValueLayout.JAVA_FLOAT, fc);
                MemorySegment outFLen = arena.allocate(ValueLayout.JAVA_LONG);
                MemorySegment outT = arena.allocate(ValueLayout.JAVA_FLOAT, tc);
                MemorySegment outTLen = arena.allocate(ValueLayout.JAVA_LONG);
                int s = (int) NativeNn.SYNOP_NN_DATA_LOADER_COLLECT_BATCH.invokeExact(
                        rawHandle(), epoch, batchIdx, outBs, outF, fc, outFLen, outT, tc, outTLen);
                if (s != SynopStatus.OK.code()) {
                    long nf = Math.max(fc, outFLen.get(ValueLayout.JAVA_LONG, 0L));
                    long nt = Math.max(tc, outTLen.get(ValueLayout.JAVA_LONG, 0L));
                    if (nf > fc || nt > tc) {
                        outF = arena.allocate(ValueLayout.JAVA_FLOAT, nf);
                        outT = arena.allocate(ValueLayout.JAVA_FLOAT, nt);
                        s = (int) NativeNn.SYNOP_NN_DATA_LOADER_COLLECT_BATCH.invokeExact(
                                rawHandle(), epoch, batchIdx, outBs, outF, nf, outFLen, outT, nt, outTLen);
                    }
                }
                if (s != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(s);
                }
                return SynopResult.ok(new DataLoaderBatch(
                        outBs.get(ValueLayout.JAVA_LONG, 0L),
                        NnTensorBridge.readFloatSlice(outF, outFLen.get(ValueLayout.JAVA_LONG, 0L)),
                        NnTensorBridge.readFloatSlice(outT, outTLen.get(ValueLayout.JAVA_LONG, 0L))));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
