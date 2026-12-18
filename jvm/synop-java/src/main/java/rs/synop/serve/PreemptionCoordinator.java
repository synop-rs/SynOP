package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.PreemptionAction;
import rs.synop.serve.ServeOutputs.PreemptionCandidate;
import rs.synop.serve.ServeOutputs.PreemptionPlanResult;

/**
 * RAII wrapper over {@code SynopServePreemptionCoordHandle}.
 */
public final class PreemptionCoordinator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private PreemptionCoordinator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<PreemptionCoordinator> create(
            int policyTag, int swapRecomputeTokenThreshold, int watermarkPages) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_PREEMPTION_COORD_NEW.invokeExact(
                    policyTag, swapRecomputeTokenThreshold, watermarkPages, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new PreemptionCoordinator(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_PREEMPTION_COORD_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<PreemptionPlanResult> plan(
            List<PreemptionCandidate> candidates, int deficitPages, int hostSwapPagesAvail) {
        try (Arena arena = Arena.ofConfined()) {
            long candLen = candidates == null ? 0L : candidates.size();
            MemorySegment candSeg = MemorySegment.NULL;
            if (candidates != null && !candidates.isEmpty()) {
                candSeg = arena.allocate(NativeServe.PREEMPTION_CANDIDATE_LAYOUT, candLen);
                long stride = NativeServe.PREEMPTION_CANDIDATE_LAYOUT.byteSize();
                for (int i = 0; i < candidates.size(); i++) {
                    candidates.get(i).writeTo(candSeg, i * stride);
                }
            }
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outReclaimed = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_PREEMPTION_PLAN.invokeExact(
                    handle.get(), candSeg, candLen, deficitPages, hostSwapPagesAvail,
                    MemorySegment.NULL, 0L, outCount, outReclaimed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long n = outCount.get(ValueLayout.JAVA_LONG, 0L);
            int reclaimed = outReclaimed.get(ValueLayout.JAVA_INT, 0L);
            if (n == 0L) {
                return SynopResult.ok(new PreemptionPlanResult(List.of(), reclaimed));
            }
            MemorySegment actionsSeg = arena.allocate(NativeServe.PREEMPTION_ACTION_LAYOUT, n);
            status = (int) NativeServe.SYNOP_SERVE_PREEMPTION_PLAN.invokeExact(
                    handle.get(), candSeg, candLen, deficitPages, hostSwapPagesAvail,
                    actionsSeg, n, outCount, outReclaimed);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long actStride = NativeServe.PREEMPTION_ACTION_LAYOUT.byteSize();
            List<PreemptionAction> actions = new ArrayList<>((int) n);
            for (long i = 0; i < n; i++) {
                actions.add(PreemptionAction.fromNative(actionsSeg, i * actStride));
            }
            return SynopResult.ok(new PreemptionPlanResult(
                    actions, outReclaimed.get(ValueLayout.JAVA_INT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
