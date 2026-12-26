using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 5: `synop-serve` POD Structs (23 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 48-byte C99 POD matching SynopServeSamplingParams (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeSamplingParamsNative
    {
        public ulong Seed;
        public float Temperature;
        public float TopP;
        public float MinP;
        public float RepetitionPenalty;
        public float PresencePenalty;
        public float FrequencyPenalty;
        public uint TopK;
        public uint MaxNewTokens;
        public uint MinNewTokens;
        public uint Flags;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeSampledTokenInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeSampledTokenInfoNative
    {
        public double Logprob;
        public double CumulativeLogprob;
        public uint TokenId;
        public uint GeneratedLen;
        public uint StopReason;
        public uint Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServeKvQuantDescInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeKvQuantDescInfoNative
    {
        public ulong BlockBytes;
        public uint PageSizeTokens;
        public uint NumKvHeads;
        public uint HeadDim;
        public uint QuantFingerprint;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServePrefixMatchInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServePrefixMatchInfoNative
    {
        public ulong RecomputeSavedTokens;
        public uint MatchedPages;
        public uint MatchedTokens;
        public uint RemainingTokenOffset;
        public uint Pad0;
    }

    /// <summary>Exact 56-byte C99 POD matching SynopServePrefixCacheMetrics (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServePrefixCacheMetricsNative
    {
        public ulong LookupTotal;
        public ulong HitTokensTotal;
        public ulong MissTokensTotal;
        public double TokenHitRatio;
        public ulong CachedPagesCurrent;
        public ulong EvictedPagesTotal;
        public uint ActiveNodesCurrent;
        public uint PinnedPagesCurrent;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeKvRewindInfo (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeKvRewindInfoNative
    {
        public ulong SeqIdRaw;
        public ulong ReclaimedBytes;
        public uint PreviousTokenLen;
        public uint CommittedTokenLen;
        public uint ReclaimedImmediatelyPages;
        public uint DeferredPinnedPages;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopServeTokenBudgetPlanner (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeTokenBudgetPlannerNative
    {
        public ulong DefaultRequestTimeoutNs;
        public uint StepTokenBudget;
        public uint MaxPrefillChunkTokens;
        public uint MaxRunningSeqs;
        public uint MaxWaitingQueueDepth;
        public uint KvPageSize;
        public uint MaxNumBatchedPrefills;
        public uint SwapRecomputeTokenThreshold;
        public uint PreemptionWatermarkPages;
        public uint MaxTenantInflightReqs;
        public byte PreemptionPolicyTag;
        public byte PeerAbortRetryLimit;
        public byte Flags;
        public byte Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopServeSubmittedIds (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeSubmittedIdsNative
    {
        public ulong ReqId;
        public ulong SeqId;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopServeStepPlanInfo (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServeStepPlanInfoNative
    {
        public uint ActiveSeqCount;
        public uint PrefillChunks;
        public uint DecodeSeqs;
        public byte IsEmpty;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServeDecodeBucketStats (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServeDecodeBucketStatsNative
    {
        public ulong ReplayCount;
        public ulong EagerFallbackCount;
        public uint BucketSize;
        public byte Captured;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 48-byte C99 POD matching SynopServeOffloadPrefetchStats (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeOffloadPrefetchStatsNative
    {
        public ulong TotalHostBytes;
        public ulong PrefetchRequests;
        public ulong HbmCacheHits;
        public ulong HbmCacheMisses;
        public ulong PcieH2dBytes;
        public uint StoredHostPages;
        public uint Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopServeStateSlotHandle (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeStateSlotHandleNative
    {
        public ulong SeqIdRaw;
        public uint SlotIndex;
        public ushort Generation;
        public byte KindTag;
        public byte Flags;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServePreemptionCandidate (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServePreemptionCandidateNative
    {
        public ulong SeqId;
        public ulong ArrivalNs;
        public uint ComputedTokens;
        public uint KvPages;
        public uint Priority;
        public byte IsDmaPinned;
        public fixed byte Pad0[3];
    }

    /// <summary>Exact 16-byte C99 POD matching SynopServePreemptionAction (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServePreemptionActionNative
    {
        public ulong SeqId;
        public uint PolicyTag;
        public uint Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopServeMinMaxUs (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeMinMaxUsNative
    {
        public ulong MinUs;
        public ulong MaxUs;
    }

    /// <summary>Exact 80-byte C99 POD matching SynopServeSloSnapshot (SYNOP_STATIC_ASSERT == 80).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeSloSnapshotNative
    {
        public ulong CapturedAtNs;
        public ulong TtftP50Us;
        public ulong TtftP99Us;
        public ulong TpotP50Us;
        public ulong TpotP99Us;
        public ulong QueueWaitP99Us;
        public ulong SpecAcceptedTokens;
        public double KvUtilizationRatio;
        public double PrefixHitRate;
        public uint KvUsedPages;
        public uint KvTotalPages;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeKvLayerTelemetryRec (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeKvLayerTelemetryRecNative
    {
        public ulong ReqIdRaw;
        public ulong TimestampNs;
        public float KvBwGbps;
        public float CoalesceRatio;
        public float CqLatencyUs;
        public ushort LayerIdx;
        public byte RecordKind;
        public byte Flags;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServeDisaggConfig (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServeDisaggConfigNative
    {
        public uint Role;
        public uint LocalPeerId;
        public uint TransferTimeoutMs;
        public uint CqWaitTimeoutMs;
        public byte MaxSpansPerWr;
        public byte EnableLayerwisePipeline;
        public byte EnableNvlinkFastPath;
        public fixed byte Pad0[5];
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeCoalescedPageRun (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeCoalescedPageRunNative
    {
        public ulong LocalByteOffset;
        public ulong RemoteByteOffset;
        public uint ByteLen;
        public uint PageCount;
        public uint StartSrcPage;
        public uint StartDstPage;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServeWeightSwapReceipt (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeWeightSwapReceiptNative
    {
        public ulong PreviousGen;
        public ulong ActiveGen;
        public uint SwappedBindingCount;
        public byte SwapKind;
        public byte RollbackRetained;
        public byte StaleMixCount;
        public byte Pad0;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeTokenStreamFrame (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeTokenStreamFrameNative
    {
        public ulong ReqIdRaw;
        public ulong TimestampNs;
        public float Logprob;
        public uint TokenId;
        public uint SeqPos;
        public byte HasLogprob;
        public byte FrameKind;
        public byte Flags;
        public byte Pad0;
    }

    /// <summary>Exact 24-byte C99 POD matching SynopServeResponseInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServeResponseInfoNative
    {
        public ulong LatencyUs;
        public uint PipelineKind;
        public uint StepsExecuted;
        public uint GeneratedTokenCount;
        public byte DeadlineMet;
        public byte SafetyClamped;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 48-byte C99 POD matching SynopServeCatalogInfo (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeCatalogInfoNative
    {
        public uint Msa2OffloadBlockTokens;
        public uint Msa2OffloadHeadDim;
        public uint Msa2OffloadPageBytes;
        public uint KvQuantKindCount;
        public uint PageLeaseKindCount;
        public uint WaitOutcomeCount;
        public uint StopReasonCount;
        public uint PreemptionPolicyCount;
        public uint DisaggRoleCount;
        public uint PipelineKindCount;
        public uint ServingAttnStrategyCount;
        public uint PubUseSymbolCount;
    }

    /// <summary>Exact 56-byte C99 POD matching SynopServeCalibrationMetrics (SYNOP_STATIC_ASSERT == 56).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeCalibrationMetrics
    {
        public ulong SampleCount;
        public double Accuracy;
        public double MeanConfidence;
        public double Ece;
        public double Mce;
        public double BrierScore;
        public double Nll;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopServeDecisionSummary (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopServeDecisionSummary
    {
        public ulong BestIndex;
        public double Confidence;
        public double Margin;
        public double Entropy;
        public double NormalizedEntropy;
        public double ExpectedScore;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopServeEscalationResult (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopServeEscalationResult
    {
        public byte FastAccepted;
        public byte ReasonBits;
        public fixed byte Pad[6];
        public double Confidence;
        public double Margin;
        public double NormalizedEntropy;
    }

    /// <summary>
    /// Stage 4 Layer 5 P/Invoke declarations over Pure C99 `synop_c_serve.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-serve` (154 C99 functions, 30 opaque handles, 26 POD structs)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsServe
    {
        static NativeMethodsServe()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Monotonic Clock & Sampling / Constrained Decoding (27 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern ulong synop_serve_monotonic_now_ns();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_sampling_params_greedy(
            uint maxNewTokens,
            SynopServeSamplingParamsNative* outParams
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_sampling_params_stochastic(
            ulong seed,
            float temperature,
            uint topK,
            float topP,
            uint maxNewTokens,
            float minP,
            float repetitionPenalty,
            SynopServeSamplingParamsNative* outParams
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_sampling_params_validate(
            SynopServeSamplingParamsNative* paramsPtr,
            byte* outIsGreedy
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_stop_criteria_new(
            uint* eosTokenIds,
            nuint eosLen,
            uint maxNewTokens,
            uint minNewTokens,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_stop_criteria_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_stop_criteria_add_sequence(
            IntPtr handle,
            uint* seqTokens,
            nuint seqLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_stop_criteria_evaluate(
            IntPtr handle,
            uint* prevGenerated,
            nuint prevLen,
            uint newToken,
            uint newGeneratedLen,
            [MarshalAs(UnmanagedType.I1)] bool grammarAccept,
            uint* outStopReason
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_logit_chain_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_add_no_repeat_ngram(
            IntPtr handle,
            uint ngramSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_add_typical_warper(
            IntPtr handle,
            float mass,
            uint minTokensToKeep
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_add_eta_warper(
            IntPtr handle,
            float epsilon,
            uint minTokensToKeep
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_add_epsilon_warper(
            IntPtr handle,
            float epsilon,
            uint minTokensToKeep
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_stage_count(
            IntPtr handle,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_logit_chain_process(
            IntPtr handle,
            ulong seqId,
            uint* historyTokens,
            nuint historyLen,
            SynopServeSamplingParamsNative* paramsPtr,
            IntPtr grammar,
            uint grammarStateId,
            float* logits,
            nuint vocabSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_apply_no_repeat_ngram(
            float* logits,
            nuint vocabSize,
            uint* historyTokens,
            nuint historyLen,
            uint ngramSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_token_sampler_new(
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_token_sampler_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_token_sampler_step(
            IntPtr handle,
            float* logits,
            nuint vocabSize,
            SynopServeSamplingParamsNative* paramsPtr,
            ulong seqId,
            ulong stepIndex,
            uint generatedLen,
            float prevCumLogprob,
            uint* historyTokens,
            nuint historyLen,
            uint* eosTokenIds,
            nuint eosLen,
            IntPtr grammar,
            uint grammarStateId,
            SynopServeSampledTokenInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_grammar_fsm_from_allowed(
            uint vocabSize,
            uint* allowedTokens,
            nuint allowedLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_grammar_fsm_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_grammar_fsm_apply_mask(
            IntPtr handle,
            ulong seqId,
            uint stateId,
            float* logits,
            nuint vocabSize,
            uint* outAllowedCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_detokenizer_new(
            byte** vocabPtrs,
            nuint* vocabLens,
            nuint vocabCount,
            uint* specialIds,
            nuint specialLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_detokenizer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_detokenizer_push_token(
            IntPtr handle,
            uint tokenId,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_detokenizer_flush(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 2. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache (20 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_quant_desc_dense_f32(
            uint pageSizeTokens,
            uint numKvHeads,
            uint headDim,
            uint numLayers,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_kv_quant_desc_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_quant_desc_info(
            IntPtr handle,
            SynopServeKvQuantDescInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_kv_pool_new(
            IntPtr quantDesc,
            uint totalBlocks,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_paged_kv_pool_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_kv_pool_stats(
            IntPtr handle,
            uint* outTotal,
            uint* outFree,
            uint* outPinned
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_prefix_radix_cache_new(
            IntPtr pool,
            IntPtr quantDesc,
            uint maxCachedPages,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_prefix_radix_cache_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_prefix_radix_insert_pages(
            IntPtr handle,
            uint* promptTokens,
            nuint promptLen,
            ulong adapterSlotId,
            byte* mmHashBytes,
            nuint mmHashLen,
            ulong* outInsertedPages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_prefix_radix_match(
            IntPtr handle,
            uint* promptTokens,
            nuint promptLen,
            ulong adapterSlotId,
            byte* mmHashBytes,
            nuint mmHashLen,
            SynopServePrefixMatchInfoNative* outMatch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_prefix_radix_metrics(
            IntPtr handle,
            SynopServePrefixCacheMetricsNative* outMetrics
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_manager_new(
            IntPtr pool,
            IntPtr quantDesc,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_kv_cache_manager_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_manager_stats(
            IntPtr handle,
            uint* outFree,
            uint* outUsed,
            uint* outPinned
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_allocate_sequence(
            IntPtr handle,
            ulong reqId,
            ulong seqId,
            uint initialPages
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_set_token_len(
            IntPtr handle,
            ulong seqId,
            uint tokenLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_write_page_tensors(
            IntPtr handle,
            ulong seqId,
            uint logicalPageIdx,
            IntPtr kPage,
            IntPtr vPage,
            uint* outBlockId
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_read_page_tensors(
            IntPtr handle,
            ulong seqId,
            uint logicalPageIdx,
            IntPtr* outK,
            IntPtr* outV,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_rewind_sequence(
            IntPtr handle,
            ulong seqId,
            uint newTokenLen,
            SynopServeKvRewindInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_kv_cache_free_sequence(
            IntPtr handle,
            ulong seqId,
            uint* outFreedPages
        );

        // ============================================================================
        // 3. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption (36 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_token_budget_planner_default(
            SynopServeTokenBudgetPlannerNative* outPlanner
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_scheduler_new(
            SynopServeTokenBudgetPlannerNative* planner,
            uint maxQueueDepth,
            uint defaultTenantQuota,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_scheduler_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_scheduler_submit_request(
            IntPtr handle,
            uint* promptTokens,
            nuint promptLen,
            uint maxNewTokens,
            uint tenantId,
            byte priority,
            SynopServeSubmittedIdsNative* outIds
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_scheduler_plan_next_step(
            IntPtr handle,
            uint availableKvPages,
            uint availableHostSwapPages,
            uint availableStateSlots,
            SynopServeStepPlanInfoNative* outPlan
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_scheduler_commit_step_progress(
            IntPtr handle,
            ulong seqId,
            uint promptTokensAdvanced,
            uint decodeTokensAdded,
            uint allocatedKvPages,
            [MarshalAs(UnmanagedType.I1)] bool finished
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_scheduler_active_sequence_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_decode_bucket_runner_new(
            uint* buckets,
            nuint bucketsLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_decode_bucket_runner_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_decode_bucket_select(
            IntPtr handle,
            uint actualBatch,
            uint* outBucket,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_decode_bucket_mark_captured(
            IntPtr handle,
            uint bucket
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_decode_bucket_snapshot_stats(
            IntPtr handle,
            SynopServeDecodeBucketStatsNative* outStats,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_governance_new(
            uint maxConcurrent,
            uint maxQueued,
            float maxKvUtilReject,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_governance_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_governance_set_tenant_policy(
            IntPtr handle,
            ulong tenantId,
            uint maxInFlightReqs,
            ushort fairShareWeight,
            byte priorityTier
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_governance_check_and_reserve(
            IntPtr handle,
            ulong tenantId,
            uint estKvPages,
            float curKvUtil,
            uint curQueued,
            uint* outMaxInFlight
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_governance_release(
            IntPtr handle,
            ulong tenantId,
            uint relKvPages,
            ulong genTokens
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_governance_fairness_score(
            IntPtr handle,
            ulong tenantId,
            ulong waitUs,
            ulong* outScore
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_offload_prefetcher_new(
            uint blockTokens,
            uint headDim,
            uint hbmCacheCapacityPages,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_offload_prefetcher_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_offload_prefetcher_offload_block(
            IntPtr handle,
            ushort layerIdx,
            uint blockId,
            float* values,
            nuint valuesLen,
            uint* outBytes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_offload_prefetcher_schedule_lookahead(
            IntPtr handle,
            ushort targetLayer,
            uint* blockIds,
            nuint blockIdsLen,
            uint* outPrefetched
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_offload_prefetcher_stats(
            IntPtr handle,
            SynopServeOffloadPrefetchStatsNative* outStats
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_state_pool_new(
            uint maxSlots,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_paged_state_pool_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_state_pool_available(
            IntPtr handle,
            uint* outAvailable
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_state_pool_alloc_ssm(
            IntPtr handle,
            ulong seqId,
            IntPtr stateTensor,
            ulong seqPos,
            SynopServeStateSlotHandleNative* outSlotHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_state_pool_cow_snapshot(
            IntPtr handle,
            SynopServeStateSlotHandleNative* slotHandle,
            byte reasonFlags,
            ulong* outSnapshotId
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_paged_state_pool_free_slot(
            IntPtr handle,
            SynopServeStateSlotHandleNative* slotHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_online_state_table_new(
            IntPtr pool,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_online_state_table_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_online_state_table_register(
            IntPtr handle,
            ulong reqId,
            ulong seqId,
            IntPtr stateTensor,
            ulong seqPos
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_online_state_table_remove(
            IntPtr handle,
            ulong seqId
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_preemption_coord_new(
            uint policyTag,
            uint swapRecomputeTokenThreshold,
            uint watermarkPages,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_preemption_coord_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_preemption_plan(
            IntPtr handle,
            SynopServePreemptionCandidateNative* candidates,
            nuint candidatesLen,
            uint deficitPages,
            uint hostSwapPagesAvail,
            SynopServePreemptionActionNative* outActions,
            nuint cap,
            nuint* outActionCount,
            uint* outReclaimedPages
        );

        // ============================================================================
        // 4. Lock-Free Telemetry (15 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_hdr_histogram_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_hdr_histogram_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_hdr_histogram_record_us(
            IntPtr handle,
            ulong latencyUs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_hdr_histogram_summary(
            IntPtr handle,
            ulong* outCount,
            double* outMeanUs,
            SynopServeMinMaxUsNative* outMinMax
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_hdr_histogram_percentile_us(
            IntPtr handle,
            double quantile,
            ulong* outUs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_sidecar_new(
            ulong seed,
            uint samplingRatePpm,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_telemetry_sidecar_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_sidecar_record_latencies(
            IntPtr handle,
            ulong ttftUs,
            ulong tpotUs,
            ulong queueWaitUs
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_sidecar_record_counters(
            IntPtr handle,
            uint kvUsed,
            uint kvTotal,
            ulong prefixHit,
            ulong prefixTotal,
            ulong specAccepted,
            ulong specProposed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_sidecar_snapshot(
            IntPtr handle,
            SynopServeSloSnapshotNative* outSnapshot
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_ring_new(
            uint capacityPow2,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_telemetry_ring_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_ring_try_push(
            IntPtr handle,
            SynopServeKvLayerTelemetryRecNative* rec,
            ulong currentIter,
            byte* outPushed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_ring_drain_batch(
            IntPtr handle,
            uint maxBatch,
            SynopServeKvLayerTelemetryRecNative* outRecs,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_telemetry_ring_stats(
            IntPtr handle,
            ulong* outEnqueued,
            ulong* outDropped,
            ulong* outLastDropIter
        );

        // ============================================================================
        // 5. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge (19 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_disagg_config_default(
            uint roleTag,
            uint localPeerId,
            [MarshalAs(UnmanagedType.I1)] bool enableLayerwisePipeline,
            SynopServeDisaggConfigNative* outConfig
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_inprocess_transfer_backend_new(
            IntPtr srcPool,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_inprocess_transfer_backend_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_inprocess_transfer_backend_register_peer(
            IntPtr handle,
            uint peerId,
            IntPtr peerPool
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_disagg_port_new(
            SynopServeDisaggConfigNative* config,
            IntPtr kvManager,
            IntPtr scheduler,
            IntPtr backend,
            IntPtr telemetry,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_disagg_port_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_disagg_port_role(
            IntPtr handle,
            uint* outRole
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_disagg_coalesce_page_runs(
            uint* srcPages,
            uint* dstPages,
            nuint count,
            ulong pageBytes,
            SynopServeCoalescedPageRunNative* outRuns,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frame_transport_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_frame_transport_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frame_transport_inject_token(
            IntPtr handle,
            ulong reqId,
            uint tokenId,
            uint seqPos,
            [MarshalAs(UnmanagedType.I1)] bool hasLogprob,
            float logprob,
            [MarshalAs(UnmanagedType.I1)] bool isFinal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frame_transport_push_outbound(
            IntPtr handle,
            ulong reqId,
            uint tokenId,
            uint seqPos,
            [MarshalAs(UnmanagedType.I1)] bool hasLogprob,
            float logprob,
            [MarshalAs(UnmanagedType.I1)] bool isFinal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frame_transport_drain_outbound(
            IntPtr handle,
            SynopServeTokenStreamFrameNative* outFrames,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_recsys_hook_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_recsys_hook_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_recsys_hook_is_cpu(
            IntPtr handle,
            byte* outIsCpu
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frontier_bridge_new_mtp(
            uint dModel,
            uint vocabSize,
            uint numDepths,
            uint verifyLen,
            ulong seed,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_frontier_bridge_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_frontier_bridge_strategy(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 6. Self-Contained Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine (31 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_runtime_bundle_from_json(
            byte* configJson,
            ulong seed,
            uint maxResidentAdapters,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_runtime_bundle_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_weight_hotswap_new(
            IntPtr runtimeBundle,
            IntPtr telemetry,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_weight_hotswap_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_weight_hotswap_current_gen(
            IntPtr handle,
            ulong* outGen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_weight_hotswap_push_cutover(
            IntPtr handle,
            IntPtr runtimeBundle,
            [MarshalAs(UnmanagedType.I1)] bool hasExpectedPrevGen,
            ulong expectedPrevGen,
            SynopServeWeightSwapReceiptNative* outReceipt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_weight_hotswap_commit(
            IntPtr handle,
            ulong expectedActiveGen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_weight_hotswap_rollback(
            IntPtr handle,
            SynopServeWeightSwapReceiptNative* outReceipt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_multi_lora_dispatcher_new(
            IntPtr runtimeBundle,
            uint maxActiveAdaptersPerBatch,
            IntPtr telemetry,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_multi_lora_dispatcher_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_multi_lora_adapter_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_speculative_coord_new(
            IntPtr runtimeBundle,
            IntPtr kvManager,
            ushort maxDraftTokens,
            uint maxBatchCandidates,
            IntPtr statePool,
            IntPtr telemetry,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_speculative_coord_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_speculative_coord_is_ready(
            IntPtr handle,
            byte* outReady
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_registry_new(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_pipeline_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_registry_route_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_registry_route_kind(
            IntPtr handle,
            byte* routeCstr,
            byte* outFound,
            uint* outKind
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_autoregressive(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle,
            SynopServeSamplingParamsNative* sampling,
            IntPtr stopEval,
            ulong seed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_encoder(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle,
            uint poolingTag,
            [MarshalAs(UnmanagedType.I1)] bool l2Normalize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_denoising_flow(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle,
            long latentDim0,
            long latentDim1,
            long latentDim2,
            uint timeEmbedDim,
            float shift
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_discrete_diffusion(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle,
            uint vocabSize,
            uint dModel,
            uint genLen,
            uint tidarBlockLen,
            ulong seed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_world_rollout(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_register_realtime_control(
            IntPtr handle,
            byte* routeCstr,
            IntPtr runtimeBundle,
            float* lower,
            float* upper,
            nuint actionDim,
            float defaultHz,
            uint historyWindow
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_pipeline_execute_tensor(
            IntPtr handle,
            byte* routeCstr,
            IntPtr inputTensor,
            ulong reqId,
            uint maxSteps,
            SynopServeResponseInfoNative* outInfo,
            uint* outTokens,
            nuint tokensCap
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_engine_new(
            byte* modelIdCstr,
            IntPtr runtimeBundle,
            IntPtr kvManager,
            IntPtr prefixCache,
            IntPtr telemetry,
            IntPtr governance,
            uint maxQueueDepth,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_serve_engine_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_engine_model_id(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_engine_active_weight_gen(
            IntPtr handle,
            ulong* outGen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_engine_slo_snapshot(
            IntPtr handle,
            SynopServeSloSnapshotNative* outSnapshot
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_engine_graceful_drain(
            IntPtr handle,
            ulong timeoutMs,
            byte* outDrained
        );

        // ============================================================================
        // 7. Full 122-Symbol Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_catalog(SynopServeCatalogInfoNative* outCatalog);

        // ============================================================================
        // 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_score_decision_candidates(
            double* rawLogScores,
            nuint numCandidates,
            double temperature,
            double* ordinalLevels,
            double* outProbs,
            SynopServeDecisionSummary* outSummary
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_compute_calibration_metrics(
            double* probsFlat,
            nuint numSamples,
            nuint numClasses,
            nuint* targets,
            nuint numBins,
            SynopServeCalibrationMetrics* outMetrics
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_fit_temperature_newton(
            double* logitsFlat,
            nuint numSamples,
            nuint numClasses,
            nuint* targets,
            nuint maxIters,
            double* outTemperature
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_evaluate_escalation_gate(
            double* probs,
            nuint numClasses,
            double minConfidence,
            double minMargin,
            double maxNormalizedEntropy,
            SynopServeEscalationResult* outResult
        );

        // ============================================================================
        // 9. Recurrent / Elastic-Depth KV-Cache Slot Policy (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_serve_recurrent_kv_effective_slots(
            uint modeTag,
            nuint maxLoops,
            nuint* outSlots
        );

        // ============================================================================
        // 10. SubCubic-LLM (arXiv:2612.40290) Dyadic Weight Input-Sum Eviction Order (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_subcubic_dyadic_eviction_order(
            nuint numGroups,
            nuint* outOrder,
            nuint outCap,
            nuint* outLen
        );
    }
}
