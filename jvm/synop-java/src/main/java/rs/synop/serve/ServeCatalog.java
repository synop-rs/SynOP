package rs.synop.serve;

import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;

/**
 * Snapshot of C99 {@code SynopServeCatalogInfo} (48 bytes).
 */
public record ServeCatalog(
        int msa2OffloadBlockTokens,
        int msa2OffloadHeadDim,
        int msa2OffloadPageBytes,
        int kvQuantKindCount,
        int pageLeaseKindCount,
        int waitOutcomeCount,
        int stopReasonCount,
        int preemptionPolicyCount,
        int disaggRoleCount,
        int pipelineKindCount,
        int servingAttnStrategyCount,
        int pubUseSymbolCount
) {
    static ServeCatalog fromNative(MemorySegment seg) {
        return new ServeCatalog(
                (int) NativeServe.VH_CAT_MSA2_OFFLOAD_BLOCK_TOKENS.get(seg, 0L),
                (int) NativeServe.VH_CAT_MSA2_OFFLOAD_HEAD_DIM.get(seg, 0L),
                (int) NativeServe.VH_CAT_MSA2_OFFLOAD_PAGE_BYTES.get(seg, 0L),
                (int) NativeServe.VH_CAT_KV_QUANT_KIND_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_PAGE_LEASE_KIND_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_WAIT_OUTCOME_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_STOP_REASON_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_PREEMPTION_POLICY_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_DISAGG_ROLE_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_PIPELINE_KIND_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_SERVING_ATTN_STRATEGY_COUNT.get(seg, 0L),
                (int) NativeServe.VH_CAT_PUB_USE_SYMBOL_COUNT.get(seg, 0L));
    }
}
