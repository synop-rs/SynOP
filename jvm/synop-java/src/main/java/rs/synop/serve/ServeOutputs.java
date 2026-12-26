package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.List;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeServe;

/**
 * Value DTO records for SynOP Layer 5 Serving Engine POD structs and multi-value results.
 */
public final class ServeOutputs {
    private ServeOutputs() {}

    /** Matches {@code SynopServeSampledTokenInfo} (32 bytes). */
    public record SampledTokenInfo(
            double logprob,
            double cumulativeLogprob,
            int tokenId,
            int generatedLen,
            int stopReason
    ) {
        static SampledTokenInfo fromNative(MemorySegment seg) {
            return new SampledTokenInfo(
                    (double) NativeServe.VH_STI_LOGPROB.get(seg, 0L),
                    (double) NativeServe.VH_STI_CUMULATIVE_LOGPROB.get(seg, 0L),
                    (int) NativeServe.VH_STI_TOKEN_ID.get(seg, 0L),
                    (int) NativeServe.VH_STI_GENERATED_LEN.get(seg, 0L),
                    (int) NativeServe.VH_STI_STOP_REASON.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeKvQuantDescInfo} (24 bytes). */
    public record KvQuantDescInfo(
            long blockBytes,
            int pageSizeTokens,
            int numKvHeads,
            int headDim,
            int quantFingerprint
    ) {
        static KvQuantDescInfo fromNative(MemorySegment seg) {
            return new KvQuantDescInfo(
                    (long) NativeServe.VH_KQD_BLOCK_BYTES.get(seg, 0L),
                    (int) NativeServe.VH_KQD_PAGE_SIZE_TOKENS.get(seg, 0L),
                    (int) NativeServe.VH_KQD_NUM_KV_HEADS.get(seg, 0L),
                    (int) NativeServe.VH_KQD_HEAD_DIM.get(seg, 0L),
                    (int) NativeServe.VH_KQD_QUANT_FINGERPRINT.get(seg, 0L));
        }
    }

    /** Stats from {@code synop_serve_paged_kv_pool_stats}. */
    public record PagedKvPoolStats(int totalBlocks, int freeBlocks, int pinnedBlocks) {}

    /** Stats from {@code synop_serve_kv_cache_manager_stats}. */
    public record KvCacheManagerStats(int freeBlocks, int usedBlocks, int pinnedBlocks) {}

    /** Result from {@code synop_serve_kv_cache_read_page_tensors}. */
    public record KvPageTensors(boolean found, Tensor kPage, Tensor vPage) implements AutoCloseable {
        @Override
        public void close() {
            if (kPage != null) {
                kPage.close();
            }
            if (vPage != null) {
                vPage.close();
            }
        }
    }

    /** Matches {@code SynopServePrefixMatchInfo} (24 bytes). */
    public record PrefixMatchInfo(
            long recomputeSavedTokens,
            int matchedPages,
            int matchedTokens,
            int remainingTokenOffset
    ) {
        static PrefixMatchInfo fromNative(MemorySegment seg) {
            return new PrefixMatchInfo(
                    (long) NativeServe.VH_PMI_RECOMPUTE_SAVED_TOKENS.get(seg, 0L),
                    (int) NativeServe.VH_PMI_MATCHED_PAGES.get(seg, 0L),
                    (int) NativeServe.VH_PMI_MATCHED_TOKENS.get(seg, 0L),
                    (int) NativeServe.VH_PMI_REMAINING_TOKEN_OFFSET.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServePrefixCacheMetrics} (56 bytes). */
    public record PrefixCacheMetrics(
            long lookupTotal,
            long hitTokensTotal,
            long missTokensTotal,
            double tokenHitRatio,
            long cachedPagesCurrent,
            long evictedPagesTotal,
            int activeNodesCurrent,
            int pinnedPagesCurrent
    ) {
        static PrefixCacheMetrics fromNative(MemorySegment seg) {
            return new PrefixCacheMetrics(
                    (long) NativeServe.VH_PCM_LOOKUP_TOTAL.get(seg, 0L),
                    (long) NativeServe.VH_PCM_HIT_TOKENS_TOTAL.get(seg, 0L),
                    (long) NativeServe.VH_PCM_MISS_TOKENS_TOTAL.get(seg, 0L),
                    (double) NativeServe.VH_PCM_TOKEN_HIT_RATIO.get(seg, 0L),
                    (long) NativeServe.VH_PCM_CACHED_PAGES_CURRENT.get(seg, 0L),
                    (long) NativeServe.VH_PCM_EVICTED_PAGES_TOTAL.get(seg, 0L),
                    (int) NativeServe.VH_PCM_ACTIVE_NODES_CURRENT.get(seg, 0L),
                    (int) NativeServe.VH_PCM_PINNED_PAGES_CURRENT.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeKvRewindInfo} (32 bytes). */
    public record KvRewindInfo(
            long seqIdRaw,
            long reclaimedBytes,
            int previousTokenLen,
            int committedTokenLen,
            int reclaimedImmediatelyPages,
            int deferredPinnedPages
    ) {
        static KvRewindInfo fromNative(MemorySegment seg) {
            return new KvRewindInfo(
                    (long) NativeServe.VH_KRI_SEQ_ID_RAW.get(seg, 0L),
                    (long) NativeServe.VH_KRI_RECLAIMED_BYTES.get(seg, 0L),
                    (int) NativeServe.VH_KRI_PREVIOUS_TOKEN_LEN.get(seg, 0L),
                    (int) NativeServe.VH_KRI_COMMITTED_TOKEN_LEN.get(seg, 0L),
                    (int) NativeServe.VH_KRI_RECLAIMED_IMMEDIATELY_PAGES.get(seg, 0L),
                    (int) NativeServe.VH_KRI_DEFERRED_PINNED_PAGES.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeSubmittedIds} (16 bytes). */
    public record SubmittedIds(long reqId, long seqId) {
        static SubmittedIds fromNative(MemorySegment seg) {
            return new SubmittedIds(
                    (long) NativeServe.VH_SID_REQ_ID.get(seg, 0L),
                    (long) NativeServe.VH_SID_SEQ_ID.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeStepPlanInfo} (16 bytes). */
    public record StepPlanInfo(
            int activeSeqCount,
            int prefillChunks,
            int decodeSeqs,
            boolean isEmpty
    ) {
        static StepPlanInfo fromNative(MemorySegment seg) {
            return new StepPlanInfo(
                    (int) NativeServe.VH_SPI_ACTIVE_SEQ_COUNT.get(seg, 0L),
                    (int) NativeServe.VH_SPI_PREFILL_CHUNKS.get(seg, 0L),
                    (int) NativeServe.VH_SPI_DECODE_SEQS.get(seg, 0L),
                    ((byte) NativeServe.VH_SPI_IS_EMPTY.get(seg, 0L)) != 0);
        }
    }

    /** Result from {@code synop_serve_decode_bucket_select}. */
    public record DecodeBucketSelection(boolean found, int bucketSize) {}

    /** Matches {@code SynopServeDecodeBucketStats} (24 bytes). */
    public record DecodeBucketStats(
            long replayCount,
            long eagerFallbackCount,
            int bucketSize,
            boolean captured
    ) {
        static DecodeBucketStats fromNative(MemorySegment seg, long baseOffset) {
            return new DecodeBucketStats(
                    (long) NativeServe.VH_DBS_REPLAY_COUNT.get(seg, baseOffset),
                    (long) NativeServe.VH_DBS_EAGER_FALLBACK_COUNT.get(seg, baseOffset),
                    (int) NativeServe.VH_DBS_BUCKET_SIZE.get(seg, baseOffset),
                    ((byte) NativeServe.VH_DBS_CAPTURED.get(seg, baseOffset)) != 0);
        }
    }

    /** Matches {@code SynopServeOffloadPrefetchStats} (48 bytes). */
    public record OffloadPrefetchStats(
            long totalHostBytes,
            long prefetchRequests,
            long hbmCacheHits,
            long hbmCacheMisses,
            long pcieH2dBytes,
            int storedHostPages
    ) {
        static OffloadPrefetchStats fromNative(MemorySegment seg) {
            return new OffloadPrefetchStats(
                    (long) NativeServe.VH_OPS_TOTAL_HOST_BYTES.get(seg, 0L),
                    (long) NativeServe.VH_OPS_PREFETCH_REQUESTS.get(seg, 0L),
                    (long) NativeServe.VH_OPS_HBM_CACHE_HITS.get(seg, 0L),
                    (long) NativeServe.VH_OPS_HBM_CACHE_MISSES.get(seg, 0L),
                    (long) NativeServe.VH_OPS_PCIE_H2D_BYTES.get(seg, 0L),
                    (int) NativeServe.VH_OPS_STORED_HOST_PAGES.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeStateSlotHandle} (16 bytes). */
    public record StateSlotHandle(
            long seqIdRaw,
            int slotIndex,
            short generation,
            byte kindTag,
            byte flags
    ) {
        MemorySegment toNative(Arena arena) {
            MemorySegment seg = arena.allocate(NativeServe.STATE_SLOT_HANDLE_LAYOUT);
            NativeServe.VH_SSH_SEQ_ID_RAW.set(seg, 0L, seqIdRaw);
            NativeServe.VH_SSH_SLOT_INDEX.set(seg, 0L, slotIndex);
            NativeServe.VH_SSH_GENERATION.set(seg, 0L, generation);
            NativeServe.VH_SSH_KIND_TAG.set(seg, 0L, kindTag);
            NativeServe.VH_SSH_FLAGS.set(seg, 0L, flags);
            return seg;
        }

        static StateSlotHandle fromNative(MemorySegment seg) {
            return new StateSlotHandle(
                    (long) NativeServe.VH_SSH_SEQ_ID_RAW.get(seg, 0L),
                    (int) NativeServe.VH_SSH_SLOT_INDEX.get(seg, 0L),
                    (short) NativeServe.VH_SSH_GENERATION.get(seg, 0L),
                    (byte) NativeServe.VH_SSH_KIND_TAG.get(seg, 0L),
                    (byte) NativeServe.VH_SSH_FLAGS.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServePreemptionCandidate} (32 bytes). */
    public record PreemptionCandidate(
            long seqId,
            long arrivalNs,
            int computedTokens,
            int kvPages,
            int priority,
            boolean isDmaPinned
    ) {
        void writeTo(MemorySegment seg, long baseOffset) {
            NativeServe.VH_PC_SEQ_ID.set(seg, baseOffset, seqId);
            NativeServe.VH_PC_ARRIVAL_NS.set(seg, baseOffset, arrivalNs);
            NativeServe.VH_PC_COMPUTED_TOKENS.set(seg, baseOffset, computedTokens);
            NativeServe.VH_PC_KV_PAGES.set(seg, baseOffset, kvPages);
            NativeServe.VH_PC_PRIORITY.set(seg, baseOffset, priority);
            NativeServe.VH_PC_IS_DMA_PINNED.set(seg, baseOffset, (byte) (isDmaPinned ? 1 : 0));
        }
    }

    /** Matches {@code SynopServePreemptionAction} (16 bytes). */
    public record PreemptionAction(long seqId, int policyTag) {
        static PreemptionAction fromNative(MemorySegment seg, long baseOffset) {
            return new PreemptionAction(
                    (long) NativeServe.VH_PA_SEQ_ID.get(seg, baseOffset),
                    (int) NativeServe.VH_PA_POLICY_TAG.get(seg, baseOffset));
        }
    }

    /** Result from {@code synop_serve_preemption_plan}. */
    public record PreemptionPlanResult(List<PreemptionAction> actions, int reclaimedPages) {}

    /** Matches {@code SynopServeMinMaxUs} (16 bytes). */
    public record MinMaxUs(long minUs, long maxUs) {
        static MinMaxUs fromNative(MemorySegment seg) {
            return new MinMaxUs(
                    (long) NativeServe.VH_MMU_MIN_US.get(seg, 0L),
                    (long) NativeServe.VH_MMU_MAX_US.get(seg, 0L));
        }
    }

    /** Result from {@code synop_serve_hdr_histogram_summary}. */
    public record HdrHistogramSummary(long count, double meanUs, MinMaxUs minMaxUs) {}

    /** Stats from {@code synop_serve_telemetry_ring_stats}. */
    public record TelemetryRingStats(long enqueued, long dropped, long lastDropIter) {}

    /** Matches {@code SynopServeCoalescedPageRun} (32 bytes). */
    public record CoalescedPageRun(
            long localByteOffset,
            long remoteByteOffset,
            int byteLen,
            int pageCount,
            int startSrcPage,
            int startDstPage
    ) {
        static CoalescedPageRun fromNative(MemorySegment seg, long baseOffset) {
            return new CoalescedPageRun(
                    (long) NativeServe.VH_CPR_LOCAL_BYTE_OFFSET.get(seg, baseOffset),
                    (long) NativeServe.VH_CPR_REMOTE_BYTE_OFFSET.get(seg, baseOffset),
                    (int) NativeServe.VH_CPR_BYTE_LEN.get(seg, baseOffset),
                    (int) NativeServe.VH_CPR_PAGE_COUNT.get(seg, baseOffset),
                    (int) NativeServe.VH_CPR_START_SRC_PAGE.get(seg, baseOffset),
                    (int) NativeServe.VH_CPR_START_DST_PAGE.get(seg, baseOffset));
        }
    }

    /** Matches {@code SynopServeWeightSwapReceipt} (24 bytes). */
    public record WeightSwapReceipt(
            long previousGen,
            long activeGen,
            int swappedBindingCount,
            byte swapKind,
            boolean rollbackRetained,
            byte staleMixCount
    ) {
        static WeightSwapReceipt fromNative(MemorySegment seg) {
            return new WeightSwapReceipt(
                    (long) NativeServe.VH_WSR_PREVIOUS_GEN.get(seg, 0L),
                    (long) NativeServe.VH_WSR_ACTIVE_GEN.get(seg, 0L),
                    (int) NativeServe.VH_WSR_SWAPPED_BINDING_COUNT.get(seg, 0L),
                    (byte) NativeServe.VH_WSR_SWAP_KIND.get(seg, 0L),
                    ((byte) NativeServe.VH_WSR_ROLLBACK_RETAINED.get(seg, 0L)) != 0,
                    (byte) NativeServe.VH_WSR_STALE_MIX_COUNT.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeTokenStreamFrame} (32 bytes). */
    public record TokenStreamFrame(
            long reqIdRaw,
            long timestampNs,
            float logprob,
            int tokenId,
            int seqPos,
            boolean hasLogprob,
            byte frameKind,
            byte flags
    ) {
        static TokenStreamFrame fromNative(MemorySegment seg, long baseOffset) {
            return new TokenStreamFrame(
                    (long) NativeServe.VH_TSF_REQ_ID_RAW.get(seg, baseOffset),
                    (long) NativeServe.VH_TSF_TIMESTAMP_NS.get(seg, baseOffset),
                    (float) NativeServe.VH_TSF_LOGPROB.get(seg, baseOffset),
                    (int) NativeServe.VH_TSF_TOKEN_ID.get(seg, baseOffset),
                    (int) NativeServe.VH_TSF_SEQ_POS.get(seg, baseOffset),
                    ((byte) NativeServe.VH_TSF_HAS_LOGPROB.get(seg, baseOffset)) != 0,
                    (byte) NativeServe.VH_TSF_FRAME_KIND.get(seg, baseOffset),
                    (byte) NativeServe.VH_TSF_FLAGS.get(seg, baseOffset));
        }
    }

    /** Matches {@code SynopServeResponseInfo} (24 bytes). */
    public record ResponseInfo(
            long latencyUs,
            int pipelineKind,
            int stepsExecuted,
            int generatedTokenCount,
            boolean deadlineMet,
            boolean safetyClamped
    ) {
        static ResponseInfo fromNative(MemorySegment seg) {
            return new ResponseInfo(
                    (long) NativeServe.VH_RI_LATENCY_US.get(seg, 0L),
                    (int) NativeServe.VH_RI_PIPELINE_KIND.get(seg, 0L),
                    (int) NativeServe.VH_RI_STEPS_EXECUTED.get(seg, 0L),
                    (int) NativeServe.VH_RI_GENERATED_TOKEN_COUNT.get(seg, 0L),
                    ((byte) NativeServe.VH_RI_DEADLINE_MET.get(seg, 0L)) != 0,
                    ((byte) NativeServe.VH_RI_SAFETY_CLAMPED.get(seg, 0L)) != 0);
        }
    }

    /** Result from {@code synop_serve_pipeline_registry_route_kind}. */
    public record RouteKindResult(boolean found, int pipelineKind) {}

    /** Result from {@code synop_serve_pipeline_execute_tensor}. */
    public record PipelineExecuteResult(ResponseInfo info, int[] generatedTokens) {}

    /** Matches {@code SynopServeCalibrationMetrics} (56 bytes). */
    public record CalibrationMetrics(
            long sampleCount,
            double accuracy,
            double meanConfidence,
            double ece,
            double mce,
            double brierScore,
            double nll
    ) {
        static CalibrationMetrics fromNative(MemorySegment seg) {
            return new CalibrationMetrics(
                    (long) NativeServe.VH_CM_SAMPLE_COUNT.get(seg, 0L),
                    (double) NativeServe.VH_CM_ACCURACY.get(seg, 0L),
                    (double) NativeServe.VH_CM_MEAN_CONFIDENCE.get(seg, 0L),
                    (double) NativeServe.VH_CM_ECE.get(seg, 0L),
                    (double) NativeServe.VH_CM_MCE.get(seg, 0L),
                    (double) NativeServe.VH_CM_BRIER_SCORE.get(seg, 0L),
                    (double) NativeServe.VH_CM_NLL.get(seg, 0L));
        }
    }

    /** Matches {@code SynopServeDecisionSummary} (48 bytes). */
    public record DecisionSummary(
            long bestIndex,
            double confidence,
            double margin,
            double entropy,
            double normalizedEntropy,
            double expectedScore
    ) {
        static DecisionSummary fromNative(MemorySegment seg) {
            return new DecisionSummary(
                    (long) NativeServe.VH_DS_BEST_INDEX.get(seg, 0L),
                    (double) NativeServe.VH_DS_CONFIDENCE.get(seg, 0L),
                    (double) NativeServe.VH_DS_MARGIN.get(seg, 0L),
                    (double) NativeServe.VH_DS_ENTROPY.get(seg, 0L),
                    (double) NativeServe.VH_DS_NORMALIZED_ENTROPY.get(seg, 0L),
                    (double) NativeServe.VH_DS_EXPECTED_SCORE.get(seg, 0L));
        }
    }

    /** Result from {@code synop_serve_score_decision_candidates}. */
    public record DecisionScoreResult(double[] probabilities, DecisionSummary summary) {}

    /** Matches {@code SynopServeEscalationResult} (32 bytes). */
    public record EscalationResult(
            boolean fastAccepted,
            int reasonBits,
            double confidence,
            double margin,
            double normalizedEntropy
    ) {
        static EscalationResult fromNative(MemorySegment seg) {
            return new EscalationResult(
                    ((byte) NativeServe.VH_ER_FAST_ACCEPTED.get(seg, 0L)) != 0,
                    Byte.toUnsignedInt((byte) NativeServe.VH_ER_REASON_BITS.get(seg, 0L)),
                    (double) NativeServe.VH_ER_CONFIDENCE.get(seg, 0L),
                    (double) NativeServe.VH_ER_MARGIN.get(seg, 0L),
                    (double) NativeServe.VH_ER_NORMALIZED_ENTROPY.get(seg, 0L));
        }
    }
}
