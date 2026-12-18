package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.StepPlanInfo;
import rs.synop.serve.ServeOutputs.SubmittedIds;

/**
 * RAII wrapper over {@code SynopServeSchedulerHandle} (continuous batching scheduler).
 */
public final class ContinuousBatchScheduler implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ContinuousBatchScheduler(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ContinuousBatchScheduler> create() {
        return create(null, 64, 16);
    }

    public static SynopResult<ContinuousBatchScheduler> create(
            TokenBudgetPlanner planner, int maxQueueDepth, int defaultTenantQuota) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pSeg = planner == null ? MemorySegment.NULL : planner.toNative(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_SCHEDULER_NEW.invokeExact(
                    pSeg, maxQueueDepth, defaultTenantQuota, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ContinuousBatchScheduler(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_SCHEDULER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SubmittedIds> submitRequest(
            int[] promptTokens, int maxNewTokens, int tenantId, byte priority) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment tokSeg = (promptTokens == null || promptTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, promptTokens);
            long tokLen = promptTokens == null ? 0L : promptTokens.length;
            MemorySegment outIds = arena.allocate(NativeServe.SUBMITTED_IDS_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_SCHEDULER_SUBMIT_REQUEST.invokeExact(
                    handle.get(), tokSeg, tokLen, maxNewTokens, tenantId, priority, outIds);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SubmittedIds.fromNative(outIds));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<StepPlanInfo> planNextStep(
            int availableKvPages, int availableHostSwapPages, int availableStateSlots) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outPlan = arena.allocate(NativeServe.STEP_PLAN_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_SCHEDULER_PLAN_NEXT_STEP.invokeExact(
                    handle.get(),
                    availableKvPages,
                    availableHostSwapPages,
                    availableStateSlots,
                    outPlan);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(StepPlanInfo.fromNative(outPlan));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> commitStepProgress(
            long seqId,
            int promptTokensAdvanced,
            int decodeTokensAdded,
            int allocatedKvPages,
            boolean finished) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_SCHEDULER_COMMIT_STEP_PROGRESS.invokeExact(
                    handle.get(),
                    seqId,
                    promptTokensAdvanced,
                    decodeTokensAdded,
                    allocatedKvPages,
                    finished);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> activeSequenceCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_SCHEDULER_ACTIVE_SEQUENCE_COUNT.invokeExact(
                    handle.get(), outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
