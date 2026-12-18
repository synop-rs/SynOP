package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeGovernanceHandle}.
 */
public final class ServingGovernance implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ServingGovernance(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ServingGovernance> create(
            int maxConcurrent, int maxQueued, float maxKvUtilReject) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_GOVERNANCE_NEW.invokeExact(
                    maxConcurrent, maxQueued, maxKvUtilReject, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ServingGovernance(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_GOVERNANCE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> setTenantPolicy(
            long tenantId, int maxInFlightReqs, short fairShareWeight, byte priorityTier) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_GOVERNANCE_SET_TENANT_POLICY.invokeExact(
                    handle.get(), tenantId, maxInFlightReqs, fairShareWeight, priorityTier);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> checkAndReserve(
            long tenantId, int estKvPages, float curKvUtil, int curQueued) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outMax = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_GOVERNANCE_CHECK_AND_RESERVE.invokeExact(
                    handle.get(), tenantId, estKvPages, curKvUtil, curQueued, outMax);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outMax.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> release(long tenantId, int relKvPages, long genTokens) {
        try {
            int status = (int) NativeServe.SYNOP_SERVE_GOVERNANCE_RELEASE.invokeExact(
                    handle.get(), tenantId, relKvPages, genTokens);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> fairnessScore(long tenantId, long waitUs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outScore = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_GOVERNANCE_FAIRNESS_SCORE.invokeExact(
                    handle.get(), tenantId, waitUs, outScore);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outScore.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
