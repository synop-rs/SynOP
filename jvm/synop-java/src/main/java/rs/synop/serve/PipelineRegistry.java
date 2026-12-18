package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.PipelineExecuteResult;
import rs.synop.serve.ServeOutputs.ResponseInfo;
import rs.synop.serve.ServeOutputs.RouteKindResult;

/**
 * RAII wrapper over {@code SynopServePipelineRegistryHandle}.
 */
public final class PipelineRegistry implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PipelineRegistry(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PipelineRegistry> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTRY_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PipelineRegistry(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_PIPELINE_REGISTRY_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> routeCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTRY_ROUTE_COUNT.invokeExact(
                    handle.get(), outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<RouteKindResult> routeKind(String route) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            MemorySegment outKind = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTRY_ROUTE_KIND.invokeExact(
                    handle.get(), routeSeg, outFound, outKind);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RouteKindResult(
                    outFound.get(ValueLayout.JAVA_BOOLEAN, 0L),
                    outKind.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerAutoregressive(
            String route,
            RuntimeBundle runtimeBundle,
            SamplingParams sampling,
            StopCriteria stopEval,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment spSeg = sampling == null ? MemorySegment.NULL : sampling.toNative(arena);
            MemorySegment stPtr = stopEval == null ? MemorySegment.NULL : stopEval.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_AUTOREGRESSIVE.invokeExact(
                    handle.get(), routeSeg, rbPtr, spSeg, stPtr, seed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerEncoder(
            String route,
            RuntimeBundle runtimeBundle,
            int poolingTag,
            boolean l2Normalize) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_ENCODER.invokeExact(
                    handle.get(), routeSeg, rbPtr, poolingTag, l2Normalize);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerDenoisingFlow(
            String route,
            RuntimeBundle runtimeBundle,
            long latentDim0,
            long latentDim1,
            long latentDim2,
            int timeEmbedDim,
            float shift) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_DENOISING_FLOW.invokeExact(
                    handle.get(),
                    routeSeg,
                    rbPtr,
                    latentDim0,
                    latentDim1,
                    latentDim2,
                    timeEmbedDim,
                    shift);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerDiscreteDiffusion(
            String route,
            RuntimeBundle runtimeBundle,
            int vocabSize,
            int dModel,
            int genLen,
            int tidarBlockLen,
            long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_DISCRETE_DIFFUSION
                    .invokeExact(
                            handle.get(),
                            routeSeg,
                            rbPtr,
                            vocabSize,
                            dModel,
                            genLen,
                            tidarBlockLen,
                            seed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerWorldRollout(String route, RuntimeBundle runtimeBundle) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_WORLD_ROLLOUT.invokeExact(
                    handle.get(), routeSeg, rbPtr);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> registerRealtimeControl(
            String route,
            RuntimeBundle runtimeBundle,
            float[] lower,
            float[] upper,
            float defaultHz,
            int historyWindow) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment loSeg = (lower == null || lower.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, lower);
            MemorySegment hiSeg = (upper == null || upper.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, upper);
            long actionDim = lower == null ? 0L : lower.length;
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_REGISTER_REALTIME_CONTROL
                    .invokeExact(
                            handle.get(),
                            routeSeg,
                            rbPtr,
                            loSeg,
                            hiSeg,
                            actionDim,
                            defaultHz,
                            historyWindow);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<PipelineExecuteResult> executeTensor(
            String route, Tensor inputTensor, long reqId, int maxSteps, int tokensCap) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment routeSeg = route == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(route);
            MemorySegment outInfo = arena.allocate(NativeServe.RESPONSE_INFO_LAYOUT);
            int cap = Math.max(0, tokensCap);
            MemorySegment outTokens = cap == 0
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.JAVA_INT, cap);
            int status = (int) NativeServe.SYNOP_SERVE_PIPELINE_EXECUTE_TENSOR.invokeExact(
                    handle.get(),
                    routeSeg,
                    ServeTensorBridge.unwrap(inputTensor),
                    reqId,
                    maxSteps,
                    outInfo,
                    outTokens,
                    (long) cap);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            ResponseInfo info = ResponseInfo.fromNative(outInfo);
            int copied = Math.min(info.generatedTokenCount(), cap);
            int[] tokens = copied == 0
                    ? new int[0]
                    : outTokens.asSlice(0L, (long) copied * ValueLayout.JAVA_INT.byteSize())
                            .toArray(ValueLayout.JAVA_INT);
            return SynopResult.ok(new PipelineExecuteResult(info, tokens));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
