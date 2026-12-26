package rs.synop.nn;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeNn;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Facade for standalone SynOP Layer 3 Neural Network utilities and catalog
 * ({@code synop_c_nn.h}, 304 symbols, 7 PODs).
 */
public final class Nn {
    private Nn() {}

    /** Populates the live Layer 3 neural network capability and struct-size catalog. */
    public static SynopResult<NnCatalog> catalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeNn.NN_CATALOG_LAYOUT);
            int status = (int) NativeNn.SYNOP_NN_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnCatalog.readFrom(out));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Applies a standalone unary port adapter projection {@code inFeatures -> outFeatures}. */
    public static SynopResult<Tensor> unaryPortAdapterApply(
            long inFeatures,
            long outFeatures,
            long seed,
            Tensor x) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outY = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeNn.SYNOP_NN_UNARY_PORT_ADAPTER_APPLY.invokeExact(
                    inFeatures, outFeatures, seed, NnTensorBridge.unwrap(x), outY);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnTensorBridge.wrap(outY.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Builds the orthonormal Helmert basis matrix of order {@code n} (flattened row-major). */
    public static SynopResult<float[]> buildHelmertBasis(long n) {
        long cap = Math.max(1L, n * n);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeNn.SYNOP_NN_BUILD_HELMERT_BASIS.invokeExact(
                    n, buf, cap, outLen);
            if (status != SynopStatus.OK.code()) {
                long needed = outLen.get(ValueLayout.JAVA_LONG, 0L);
                if (needed > cap) {
                    buf = arena.allocate(ValueLayout.JAVA_FLOAT, needed);
                    status = (int) NativeNn.SYNOP_NN_BUILD_HELMERT_BASIS.invokeExact(
                            n, buf, needed, outLen);
                }
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnTensorBridge.readFloatSlice(buf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Joins a parameter path prefix and parameter name according to {@code synop-nn} conventions. */
    public static SynopResult<String> joinParamPath(String prefix, String name) {
        long cap = Math.max(64L, (prefix == null ? 0L : prefix.length()) + (name == null ? 0L : name.length()) + 16L);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = NnTensorBridge.allocCString(arena, prefix);
            MemorySegment nSeg = NnTensorBridge.allocCString(arena, name);
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_BYTE, cap);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeNn.SYNOP_NN_JOIN_PARAM_PATH.invokeExact(
                    pSeg, nSeg, outBuf, cap, outLen);
            if (status != SynopStatus.OK.code()) {
                long needed = outLen.get(ValueLayout.JAVA_LONG, 0L) + 1L;
                if (needed > cap) {
                    outBuf = arena.allocate(ValueLayout.JAVA_BYTE, needed);
                    status = (int) NativeNn.SYNOP_NN_JOIN_PARAM_PATH.invokeExact(
                            pSeg, nSeg, outBuf, needed, outLen);
                }
            }
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnTensorBridge.readUtf8Bytes(outBuf, outLen.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Samples logit-normal rectified-flow training timesteps in {@code (0, 1)}. */
    public static SynopResult<float[]> sampleLogitNormal(
            long batch,
            float mean,
            float stdDev,
            long seed,
            long stepIdx) {
        long cap = Math.max(1L, batch);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT, cap);
            int status = (int) NativeNn.SYNOP_NN_NOISE_FLOW_SAMPLE_LOGIT_NORMAL.invokeExact(
                    batch, mean, stdDev, seed, stepIdx, out, cap);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnTensorBridge.readFloatSlice(out, batch));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes sinusoidal timestep embeddings for {@code timesteps} with output dimension {@code dim}. */
    public static SynopResult<Tensor> sinusoidalEmbedding(
            float[] timesteps,
            long dim,
            float maxPeriod) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tsSeg = NnTensorBridge.allocFloats(arena, timesteps);
            long len = timesteps == null ? 0L : timesteps.length;
            MemorySegment outEmb = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeNn.SYNOP_NN_NOISE_FLOW_SINUSOIDAL_EMBEDDING.invokeExact(
                    tsSeg, len, dim, maxPeriod, outEmb);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NnTensorBridge.wrap(outEmb.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Computes NAVER AI Lab DLoop stage confidence over drafted token probabilities. */
    public static SynopResult<Float> dloopStageConfidence(
            float[] probs,
            NnEnums.DLoopConfidenceMetric metric) {
        if (metric == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "metric is null");
        }
        return dloopStageConfidence(probs, metric.tag());
    }

    /** Computes NAVER AI Lab DLoop stage confidence using a raw C99 metric tag. */
    public static SynopResult<Float> dloopStageConfidence(float[] probs, int metricTag) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment probsSeg;
            long count;
            if (probs == null) {
                probsSeg = MemorySegment.NULL;
                count = 0L;
            } else if (probs.length == 0) {
                probsSeg = arena.allocate(ValueLayout.JAVA_FLOAT, 1L);
                count = 0L;
            } else {
                probsSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, probs);
                count = probs.length;
            }
            MemorySegment outScore = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeNn.SYNOP_NN_DLOOP_STAGE_CONFIDENCE.invokeExact(
                    probsSeg, count, metricTag, outScore);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outScore.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
