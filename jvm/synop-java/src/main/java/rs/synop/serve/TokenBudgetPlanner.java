package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;

/**
 * Continuous batching token budget planner matching C99 {@code SynopServeTokenBudgetPlanner} (48 bytes).
 */
public record TokenBudgetPlanner(
        long defaultRequestTimeoutNs,
        int stepTokenBudget,
        int maxPrefillChunkTokens,
        int maxRunningSeqs,
        int maxWaitingQueueDepth,
        int kvPageSize,
        int maxNumBatchedPrefills,
        int swapRecomputeTokenThreshold,
        int preemptionWatermarkPages,
        int maxTenantInflightReqs,
        byte preemptionPolicyTag,
        byte peerAbortRetryLimit,
        byte flags
) {
    public static SynopResult<TokenBudgetPlanner> createDefault() {
        return Serve.tokenBudgetPlannerDefault();
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeServe.TOKEN_BUDGET_PLANNER_LAYOUT);
        NativeServe.VH_TBP_DEFAULT_REQUEST_TIMEOUT_NS.set(seg, 0L, defaultRequestTimeoutNs);
        NativeServe.VH_TBP_STEP_TOKEN_BUDGET.set(seg, 0L, stepTokenBudget);
        NativeServe.VH_TBP_MAX_PREFILL_CHUNK_TOKENS.set(seg, 0L, maxPrefillChunkTokens);
        NativeServe.VH_TBP_MAX_RUNNING_SEQS.set(seg, 0L, maxRunningSeqs);
        NativeServe.VH_TBP_MAX_WAITING_QUEUE_DEPTH.set(seg, 0L, maxWaitingQueueDepth);
        NativeServe.VH_TBP_KV_PAGE_SIZE.set(seg, 0L, kvPageSize);
        NativeServe.VH_TBP_MAX_NUM_BATCHED_PREFILLS.set(seg, 0L, maxNumBatchedPrefills);
        NativeServe.VH_TBP_SWAP_RECOMPUTE_TOKEN_THRESHOLD.set(seg, 0L, swapRecomputeTokenThreshold);
        NativeServe.VH_TBP_PREEMPTION_WATERMARK_PAGES.set(seg, 0L, preemptionWatermarkPages);
        NativeServe.VH_TBP_MAX_TENANT_INFLIGHT_REQS.set(seg, 0L, maxTenantInflightReqs);
        NativeServe.VH_TBP_PREEMPTION_POLICY_TAG.set(seg, 0L, preemptionPolicyTag);
        NativeServe.VH_TBP_PEER_ABORT_RETRY_LIMIT.set(seg, 0L, peerAbortRetryLimit);
        NativeServe.VH_TBP_FLAGS.set(seg, 0L, flags);
        return seg;
    }

    static TokenBudgetPlanner fromNative(MemorySegment seg) {
        return new TokenBudgetPlanner(
                (long) NativeServe.VH_TBP_DEFAULT_REQUEST_TIMEOUT_NS.get(seg, 0L),
                (int) NativeServe.VH_TBP_STEP_TOKEN_BUDGET.get(seg, 0L),
                (int) NativeServe.VH_TBP_MAX_PREFILL_CHUNK_TOKENS.get(seg, 0L),
                (int) NativeServe.VH_TBP_MAX_RUNNING_SEQS.get(seg, 0L),
                (int) NativeServe.VH_TBP_MAX_WAITING_QUEUE_DEPTH.get(seg, 0L),
                (int) NativeServe.VH_TBP_KV_PAGE_SIZE.get(seg, 0L),
                (int) NativeServe.VH_TBP_MAX_NUM_BATCHED_PREFILLS.get(seg, 0L),
                (int) NativeServe.VH_TBP_SWAP_RECOMPUTE_TOKEN_THRESHOLD.get(seg, 0L),
                (int) NativeServe.VH_TBP_PREEMPTION_WATERMARK_PAGES.get(seg, 0L),
                (int) NativeServe.VH_TBP_MAX_TENANT_INFLIGHT_REQS.get(seg, 0L),
                (byte) NativeServe.VH_TBP_PREEMPTION_POLICY_TAG.get(seg, 0L),
                (byte) NativeServe.VH_TBP_PEER_ABORT_RETRY_LIMIT.get(seg, 0L),
                (byte) NativeServe.VH_TBP_FLAGS.get(seg, 0L));
    }
}
