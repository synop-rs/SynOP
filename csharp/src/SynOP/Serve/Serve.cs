using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Serve
{
    // ============================================================================
    // Strongly-Typed Tag Enums Matching `synop_c_serve.h`
    // ============================================================================

    /// <summary>Stop criteria discriminant matching `SYNOP_SERVE_STOP_*`.</summary>
    public enum StopReason : uint
    {
        NotStopped = 0u,
        EosToken = 1u,
        StopSequenceMatched = 2u,
        MaxNewTokensReached = 3u,
        GrammarAcceptedAndClosed = 4u,
        Cancelled = 5u,
        PeerAborted = 6u,
    }

    /// <summary>KV preemption policy matching `SYNOP_SERVE_PREEMPT_*`.</summary>
    public enum PreemptionPolicy : uint
    {
        Recompute = 0u,
        SwapToHostPinned = 1u,
        AdaptiveRecomputeOrSwap = 2u,
    }

    /// <summary>Disaggregated prefill/decode role matching `SYNOP_SERVE_DISAGG_*`.</summary>
    public enum DisaggRole : uint
    {
        Prefill = 0u,
        Decode = 1u,
        Hybrid = 2u,
    }

    /// <summary>Encoder pooling strategy matching `SYNOP_SERVE_POOLING_*`.</summary>
    public enum EncoderPoolingMode : uint
    {
        MeanPool = 0u,
        ClsFirstToken = 1u,
        LastToken = 2u,
    }

    /// <summary>Registered serving pipeline kind matching `SYNOP_SERVE_PIPELINE_*`.</summary>
    public enum PipelineKind : uint
    {
        Autoregressive = 0u,
        Encoder = 1u,
        DenoisingFlow = 2u,
        DiscreteDiffusion = 3u,
        WorldRollout = 4u,
        RealtimeControl = 5u,
        Custom = 6u,
    }

    /// <summary>Escalation trigger bitmask matching `SYNOP_SERVE_ESCALATE_*`.</summary>
    [Flags]
    public enum EscalationReasonFlags : byte
    {
        None = 0,
        LowConfidence = 1 << 0,
        NarrowMargin = 1 << 1,
        HighEntropy = 1 << 2,
        HighOrdinalDispersion = 1 << 3,
    }

    /// <summary>Recurrent / elastic-depth KV-cache slot mode matching `SYNOP_SERVE_RECURRENT_KV_*`.</summary>
    public enum RecurrentKvCacheMode : uint
    {
        PerLoop = 0u,
        LastLoop = 1u,
    }

    // ============================================================================
    // Managed Value Structs Mirroring All 23 Layer 5 PODs & Composite Results
    // ============================================================================

    /// <summary>Managed configuration mirroring `SynopServeSamplingParams` (48B C99 POD).</summary>
    public struct SamplingParams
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

        internal static SamplingParams FromNative(SynopServeSamplingParamsNative raw)
        {
            SamplingParams p;
            p.Seed = raw.Seed;
            p.Temperature = raw.Temperature;
            p.TopP = raw.TopP;
            p.MinP = raw.MinP;
            p.RepetitionPenalty = raw.RepetitionPenalty;
            p.PresencePenalty = raw.PresencePenalty;
            p.FrequencyPenalty = raw.FrequencyPenalty;
            p.TopK = raw.TopK;
            p.MaxNewTokens = raw.MaxNewTokens;
            p.MinNewTokens = raw.MinNewTokens;
            p.Flags = raw.Flags;
            return p;
        }

        internal SynopServeSamplingParamsNative ToNative()
        {
            SynopServeSamplingParamsNative raw;
            raw.Seed = Seed;
            raw.Temperature = Temperature;
            raw.TopP = TopP;
            raw.MinP = MinP;
            raw.RepetitionPenalty = RepetitionPenalty;
            raw.PresencePenalty = PresencePenalty;
            raw.FrequencyPenalty = FrequencyPenalty;
            raw.TopK = TopK;
            raw.MaxNewTokens = MaxNewTokens;
            raw.MinNewTokens = MinNewTokens;
            raw.Flags = Flags;
            return raw;
        }
    }

    /// <summary>Managed snapshot of `SynopServeSampledTokenInfo` (32B C99 POD).</summary>
    public readonly struct SampledTokenInfo
    {
        public readonly double Logprob;
        public readonly double CumulativeLogprob;
        public readonly uint TokenId;
        public readonly uint GeneratedLen;
        public readonly StopReason StopReason;

        internal SampledTokenInfo(SynopServeSampledTokenInfoNative raw)
        {
            Logprob = raw.Logprob;
            CumulativeLogprob = raw.CumulativeLogprob;
            TokenId = raw.TokenId;
            GeneratedLen = raw.GeneratedLen;
            StopReason = (StopReason)raw.StopReason;
        }
    }

    /// <summary>Managed snapshot of `SynopServeKvQuantDescInfo` (24B C99 POD).</summary>
    public readonly struct KvQuantDescInfo
    {
        public readonly ulong BlockBytes;
        public readonly uint PageSizeTokens;
        public readonly uint NumKvHeads;
        public readonly uint HeadDim;
        public readonly uint QuantFingerprint;

        internal KvQuantDescInfo(SynopServeKvQuantDescInfoNative raw)
        {
            BlockBytes = raw.BlockBytes;
            PageSizeTokens = raw.PageSizeTokens;
            NumKvHeads = raw.NumKvHeads;
            HeadDim = raw.HeadDim;
            QuantFingerprint = raw.QuantFingerprint;
        }
    }

    /// <summary>Managed snapshot of `SynopServePrefixMatchInfo` (24B C99 POD).</summary>
    public readonly struct PrefixMatchInfo
    {
        public readonly ulong RecomputeSavedTokens;
        public readonly uint MatchedPages;
        public readonly uint MatchedTokens;
        public readonly uint RemainingTokenOffset;

        internal PrefixMatchInfo(SynopServePrefixMatchInfoNative raw)
        {
            RecomputeSavedTokens = raw.RecomputeSavedTokens;
            MatchedPages = raw.MatchedPages;
            MatchedTokens = raw.MatchedTokens;
            RemainingTokenOffset = raw.RemainingTokenOffset;
        }
    }

    /// <summary>Managed snapshot of `SynopServePrefixCacheMetrics` (56B C99 POD).</summary>
    public readonly struct PrefixCacheMetrics
    {
        public readonly ulong LookupTotal;
        public readonly ulong HitTokensTotal;
        public readonly ulong MissTokensTotal;
        public readonly double TokenHitRatio;
        public readonly ulong CachedPagesCurrent;
        public readonly ulong EvictedPagesTotal;
        public readonly uint ActiveNodesCurrent;
        public readonly uint PinnedPagesCurrent;

        internal PrefixCacheMetrics(SynopServePrefixCacheMetricsNative raw)
        {
            LookupTotal = raw.LookupTotal;
            HitTokensTotal = raw.HitTokensTotal;
            MissTokensTotal = raw.MissTokensTotal;
            TokenHitRatio = raw.TokenHitRatio;
            CachedPagesCurrent = raw.CachedPagesCurrent;
            EvictedPagesTotal = raw.EvictedPagesTotal;
            ActiveNodesCurrent = raw.ActiveNodesCurrent;
            PinnedPagesCurrent = raw.PinnedPagesCurrent;
        }
    }

    /// <summary>Managed snapshot of `SynopServeKvRewindInfo` (32B C99 POD).</summary>
    public readonly struct KvRewindInfo
    {
        public readonly ulong SeqIdRaw;
        public readonly ulong ReclaimedBytes;
        public readonly uint PreviousTokenLen;
        public readonly uint CommittedTokenLen;
        public readonly uint ReclaimedImmediatelyPages;
        public readonly uint DeferredPinnedPages;

        internal KvRewindInfo(SynopServeKvRewindInfoNative raw)
        {
            SeqIdRaw = raw.SeqIdRaw;
            ReclaimedBytes = raw.ReclaimedBytes;
            PreviousTokenLen = raw.PreviousTokenLen;
            CommittedTokenLen = raw.CommittedTokenLen;
            ReclaimedImmediatelyPages = raw.ReclaimedImmediatelyPages;
            DeferredPinnedPages = raw.DeferredPinnedPages;
        }
    }

    /// <summary>Managed planner configuration mirroring `SynopServeTokenBudgetPlanner` (48B C99 POD).</summary>
    public struct TokenBudgetPlanner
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

        internal static TokenBudgetPlanner FromNative(SynopServeTokenBudgetPlannerNative raw)
        {
            TokenBudgetPlanner p;
            p.DefaultRequestTimeoutNs = raw.DefaultRequestTimeoutNs;
            p.StepTokenBudget = raw.StepTokenBudget;
            p.MaxPrefillChunkTokens = raw.MaxPrefillChunkTokens;
            p.MaxRunningSeqs = raw.MaxRunningSeqs;
            p.MaxWaitingQueueDepth = raw.MaxWaitingQueueDepth;
            p.KvPageSize = raw.KvPageSize;
            p.MaxNumBatchedPrefills = raw.MaxNumBatchedPrefills;
            p.SwapRecomputeTokenThreshold = raw.SwapRecomputeTokenThreshold;
            p.PreemptionWatermarkPages = raw.PreemptionWatermarkPages;
            p.MaxTenantInflightReqs = raw.MaxTenantInflightReqs;
            p.PreemptionPolicyTag = raw.PreemptionPolicyTag;
            p.PeerAbortRetryLimit = raw.PeerAbortRetryLimit;
            p.Flags = raw.Flags;
            return p;
        }

        internal SynopServeTokenBudgetPlannerNative ToNative()
        {
            SynopServeTokenBudgetPlannerNative raw;
            raw.DefaultRequestTimeoutNs = DefaultRequestTimeoutNs;
            raw.StepTokenBudget = StepTokenBudget;
            raw.MaxPrefillChunkTokens = MaxPrefillChunkTokens;
            raw.MaxRunningSeqs = MaxRunningSeqs;
            raw.MaxWaitingQueueDepth = MaxWaitingQueueDepth;
            raw.KvPageSize = KvPageSize;
            raw.MaxNumBatchedPrefills = MaxNumBatchedPrefills;
            raw.SwapRecomputeTokenThreshold = SwapRecomputeTokenThreshold;
            raw.PreemptionWatermarkPages = PreemptionWatermarkPages;
            raw.MaxTenantInflightReqs = MaxTenantInflightReqs;
            raw.PreemptionPolicyTag = PreemptionPolicyTag;
            raw.PeerAbortRetryLimit = PeerAbortRetryLimit;
            raw.Flags = Flags;
            raw.Pad0 = 0;
            return raw;
        }
    }

    /// <summary>Managed snapshot of `SynopServeSubmittedIds` (16B C99 POD).</summary>
    public readonly struct SubmittedIds
    {
        public readonly ulong ReqId;
        public readonly ulong SeqId;

        internal SubmittedIds(SynopServeSubmittedIdsNative raw)
        {
            ReqId = raw.ReqId;
            SeqId = raw.SeqId;
        }
    }

    /// <summary>Managed snapshot of `SynopServeStepPlanInfo` (16B C99 POD).</summary>
    public readonly struct StepPlanInfo
    {
        public readonly uint ActiveSeqCount;
        public readonly uint PrefillChunks;
        public readonly uint DecodeSeqs;
        public readonly bool IsEmpty;

        internal StepPlanInfo(SynopServeStepPlanInfoNative raw)
        {
            ActiveSeqCount = raw.ActiveSeqCount;
            PrefillChunks = raw.PrefillChunks;
            DecodeSeqs = raw.DecodeSeqs;
            IsEmpty = raw.IsEmpty != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopServeDecodeBucketStats` (24B C99 POD).</summary>
    public readonly struct DecodeBucketStats
    {
        public readonly ulong ReplayCount;
        public readonly ulong EagerFallbackCount;
        public readonly uint BucketSize;
        public readonly bool Captured;

        internal DecodeBucketStats(SynopServeDecodeBucketStatsNative raw)
        {
            ReplayCount = raw.ReplayCount;
            EagerFallbackCount = raw.EagerFallbackCount;
            BucketSize = raw.BucketSize;
            Captured = raw.Captured != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopServeOffloadPrefetchStats` (48B C99 POD).</summary>
    public readonly struct OffloadPrefetchStats
    {
        public readonly ulong TotalHostBytes;
        public readonly ulong PrefetchRequests;
        public readonly ulong HbmCacheHits;
        public readonly ulong HbmCacheMisses;
        public readonly ulong PcieH2dBytes;
        public readonly uint StoredHostPages;

        internal OffloadPrefetchStats(SynopServeOffloadPrefetchStatsNative raw)
        {
            TotalHostBytes = raw.TotalHostBytes;
            PrefetchRequests = raw.PrefetchRequests;
            HbmCacheHits = raw.HbmCacheHits;
            HbmCacheMisses = raw.HbmCacheMisses;
            PcieH2dBytes = raw.PcieH2dBytes;
            StoredHostPages = raw.StoredHostPages;
        }
    }

    /// <summary>Managed descriptor mirroring `SynopServeStateSlotHandle` (16B C99 POD).</summary>
    public struct StateSlotHandle
    {
        public ulong SeqIdRaw;
        public uint SlotIndex;
        public ushort Generation;
        public byte KindTag;
        public byte Flags;

        internal static StateSlotHandle FromNative(SynopServeStateSlotHandleNative raw)
        {
            StateSlotHandle h;
            h.SeqIdRaw = raw.SeqIdRaw;
            h.SlotIndex = raw.SlotIndex;
            h.Generation = raw.Generation;
            h.KindTag = raw.KindTag;
            h.Flags = raw.Flags;
            return h;
        }

        internal SynopServeStateSlotHandleNative ToNative()
        {
            SynopServeStateSlotHandleNative raw;
            raw.SeqIdRaw = SeqIdRaw;
            raw.SlotIndex = SlotIndex;
            raw.Generation = Generation;
            raw.KindTag = KindTag;
            raw.Flags = Flags;
            return raw;
        }
    }

    /// <summary>Managed input mirroring `SynopServePreemptionCandidate` (32B C99 POD).</summary>
    public struct PreemptionCandidate
    {
        public ulong SeqId;
        public ulong ArrivalNs;
        public uint ComputedTokens;
        public uint KvPages;
        public uint Priority;
        public bool IsDmaPinned;

        public PreemptionCandidate(
            ulong seqId,
            ulong arrivalNs,
            uint computedTokens,
            uint kvPages,
            uint priority,
            bool isDmaPinned)
        {
            SeqId = seqId;
            ArrivalNs = arrivalNs;
            ComputedTokens = computedTokens;
            KvPages = kvPages;
            Priority = priority;
            IsDmaPinned = isDmaPinned;
        }

        internal unsafe SynopServePreemptionCandidateNative ToNative()
        {
            SynopServePreemptionCandidateNative raw = default;
            raw.SeqId = SeqId;
            raw.ArrivalNs = ArrivalNs;
            raw.ComputedTokens = ComputedTokens;
            raw.KvPages = KvPages;
            raw.Priority = Priority;
            raw.IsDmaPinned = IsDmaPinned ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed snapshot of `SynopServePreemptionAction` (16B C99 POD).</summary>
    public readonly struct PreemptionAction
    {
        public readonly ulong SeqId;
        public readonly PreemptionPolicy Policy;

        internal PreemptionAction(SynopServePreemptionActionNative raw)
        {
            SeqId = raw.SeqId;
            Policy = (PreemptionPolicy)raw.PolicyTag;
        }
    }

    /// <summary>Managed snapshot of `SynopServeMinMaxUs` (16B C99 POD).</summary>
    public readonly struct MinMaxUs
    {
        public readonly ulong Min;
        public readonly ulong Max;

        internal MinMaxUs(SynopServeMinMaxUsNative raw)
        {
            Min = raw.MinUs;
            Max = raw.MaxUs;
        }
    }

    /// <summary>Managed snapshot of `SynopServeSloSnapshot` (80B C99 POD).</summary>
    public readonly struct SloSnapshot
    {
        public readonly ulong CapturedAtNs;
        public readonly ulong TtftP50Us;
        public readonly ulong TtftP99Us;
        public readonly ulong TpotP50Us;
        public readonly ulong TpotP99Us;
        public readonly ulong QueueWaitP99Us;
        public readonly ulong SpecAcceptedTokens;
        public readonly double KvUtilizationRatio;
        public readonly double PrefixHitRate;
        public readonly uint KvUsedPages;
        public readonly uint KvTotalPages;

        internal SloSnapshot(SynopServeSloSnapshotNative raw)
        {
            CapturedAtNs = raw.CapturedAtNs;
            TtftP50Us = raw.TtftP50Us;
            TtftP99Us = raw.TtftP99Us;
            TpotP50Us = raw.TpotP50Us;
            TpotP99Us = raw.TpotP99Us;
            QueueWaitP99Us = raw.QueueWaitP99Us;
            SpecAcceptedTokens = raw.SpecAcceptedTokens;
            KvUtilizationRatio = raw.KvUtilizationRatio;
            PrefixHitRate = raw.PrefixHitRate;
            KvUsedPages = raw.KvUsedPages;
            KvTotalPages = raw.KvTotalPages;
        }
    }

    /// <summary>Managed telemetry record mirroring `SynopServeKvLayerTelemetryRec` (32B C99 POD).</summary>
    public struct KvLayerTelemetryRec
    {
        public ulong ReqIdRaw;
        public ulong TimestampNs;
        public float KvBwGbps;
        public float CoalesceRatio;
        public float CqLatencyUs;
        public ushort LayerIdx;
        public byte RecordKind;
        public byte Flags;

        internal static KvLayerTelemetryRec FromNative(SynopServeKvLayerTelemetryRecNative raw)
        {
            KvLayerTelemetryRec r;
            r.ReqIdRaw = raw.ReqIdRaw;
            r.TimestampNs = raw.TimestampNs;
            r.KvBwGbps = raw.KvBwGbps;
            r.CoalesceRatio = raw.CoalesceRatio;
            r.CqLatencyUs = raw.CqLatencyUs;
            r.LayerIdx = raw.LayerIdx;
            r.RecordKind = raw.RecordKind;
            r.Flags = raw.Flags;
            return r;
        }

        internal SynopServeKvLayerTelemetryRecNative ToNative()
        {
            SynopServeKvLayerTelemetryRecNative raw;
            raw.ReqIdRaw = ReqIdRaw;
            raw.TimestampNs = TimestampNs;
            raw.KvBwGbps = KvBwGbps;
            raw.CoalesceRatio = CoalesceRatio;
            raw.CqLatencyUs = CqLatencyUs;
            raw.LayerIdx = LayerIdx;
            raw.RecordKind = RecordKind;
            raw.Flags = Flags;
            return raw;
        }
    }

    /// <summary>Managed configuration mirroring `SynopServeDisaggConfig` (24B C99 POD).</summary>
    public struct DisaggConfig
    {
        public DisaggRole Role;
        public uint LocalPeerId;
        public uint TransferTimeoutMs;
        public uint CqWaitTimeoutMs;
        public byte MaxSpansPerWr;
        public bool EnableLayerwisePipeline;
        public bool EnableNvlinkFastPath;

        internal static DisaggConfig FromNative(SynopServeDisaggConfigNative raw)
        {
            DisaggConfig cfg;
            cfg.Role = (DisaggRole)raw.Role;
            cfg.LocalPeerId = raw.LocalPeerId;
            cfg.TransferTimeoutMs = raw.TransferTimeoutMs;
            cfg.CqWaitTimeoutMs = raw.CqWaitTimeoutMs;
            cfg.MaxSpansPerWr = raw.MaxSpansPerWr;
            cfg.EnableLayerwisePipeline = raw.EnableLayerwisePipeline != 0;
            cfg.EnableNvlinkFastPath = raw.EnableNvlinkFastPath != 0;
            return cfg;
        }

        internal unsafe SynopServeDisaggConfigNative ToNative()
        {
            SynopServeDisaggConfigNative raw = default;
            raw.Role = (uint)Role;
            raw.LocalPeerId = LocalPeerId;
            raw.TransferTimeoutMs = TransferTimeoutMs;
            raw.CqWaitTimeoutMs = CqWaitTimeoutMs;
            raw.MaxSpansPerWr = MaxSpansPerWr;
            raw.EnableLayerwisePipeline = EnableLayerwisePipeline ? (byte)1 : (byte)0;
            raw.EnableNvlinkFastPath = EnableNvlinkFastPath ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed snapshot of `SynopServeCoalescedPageRun` (32B C99 POD).</summary>
    public readonly struct CoalescedPageRun
    {
        public readonly ulong LocalByteOffset;
        public readonly ulong RemoteByteOffset;
        public readonly uint ByteLen;
        public readonly uint PageCount;
        public readonly uint StartSrcPage;
        public readonly uint StartDstPage;

        internal CoalescedPageRun(SynopServeCoalescedPageRunNative raw)
        {
            LocalByteOffset = raw.LocalByteOffset;
            RemoteByteOffset = raw.RemoteByteOffset;
            ByteLen = raw.ByteLen;
            PageCount = raw.PageCount;
            StartSrcPage = raw.StartSrcPage;
            StartDstPage = raw.StartDstPage;
        }
    }

    /// <summary>Managed snapshot of `SynopServeWeightSwapReceipt` (24B C99 POD).</summary>
    public readonly struct WeightSwapReceipt
    {
        public readonly ulong PreviousGen;
        public readonly ulong ActiveGen;
        public readonly uint SwappedBindingCount;
        public readonly byte SwapKind;
        public readonly bool RollbackRetained;
        public readonly byte StaleMixCount;

        internal WeightSwapReceipt(SynopServeWeightSwapReceiptNative raw)
        {
            PreviousGen = raw.PreviousGen;
            ActiveGen = raw.ActiveGen;
            SwappedBindingCount = raw.SwappedBindingCount;
            SwapKind = raw.SwapKind;
            RollbackRetained = raw.RollbackRetained != 0;
            StaleMixCount = raw.StaleMixCount;
        }
    }

    /// <summary>Managed snapshot of `SynopServeTokenStreamFrame` (32B C99 POD).</summary>
    public readonly struct TokenStreamFrame
    {
        public readonly ulong ReqIdRaw;
        public readonly ulong TimestampNs;
        public readonly float Logprob;
        public readonly uint TokenId;
        public readonly uint SeqPos;
        public readonly bool HasLogprob;
        public readonly byte FrameKind;
        public readonly byte Flags;

        internal TokenStreamFrame(SynopServeTokenStreamFrameNative raw)
        {
            ReqIdRaw = raw.ReqIdRaw;
            TimestampNs = raw.TimestampNs;
            Logprob = raw.Logprob;
            TokenId = raw.TokenId;
            SeqPos = raw.SeqPos;
            HasLogprob = raw.HasLogprob != 0;
            FrameKind = raw.FrameKind;
            Flags = raw.Flags;
        }
    }

    /// <summary>Managed snapshot of `SynopServeResponseInfo` (24B C99 POD).</summary>
    public readonly struct ServeResponseInfo
    {
        public readonly ulong LatencyUs;
        public readonly PipelineKind PipelineKind;
        public readonly uint StepsExecuted;
        public readonly uint GeneratedTokenCount;
        public readonly bool DeadlineMet;
        public readonly bool SafetyClamped;

        internal ServeResponseInfo(SynopServeResponseInfoNative raw)
        {
            LatencyUs = raw.LatencyUs;
            PipelineKind = (PipelineKind)raw.PipelineKind;
            StepsExecuted = raw.StepsExecuted;
            GeneratedTokenCount = raw.GeneratedTokenCount;
            DeadlineMet = raw.DeadlineMet != 0;
            SafetyClamped = raw.SafetyClamped != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopServeCatalogInfo` (48B C99 POD).</summary>
    public readonly struct ServeCatalogInfo
    {
        public readonly uint Msa2OffloadBlockTokens;
        public readonly uint Msa2OffloadHeadDim;
        public readonly uint Msa2OffloadPageBytes;
        public readonly uint KvQuantKindCount;
        public readonly uint PageLeaseKindCount;
        public readonly uint WaitOutcomeCount;
        public readonly uint StopReasonCount;
        public readonly uint PreemptionPolicyCount;
        public readonly uint DisaggRoleCount;
        public readonly uint PipelineKindCount;
        public readonly uint ServingAttnStrategyCount;
        public readonly uint PubUseSymbolCount;

        internal ServeCatalogInfo(SynopServeCatalogInfoNative raw)
        {
            Msa2OffloadBlockTokens = raw.Msa2OffloadBlockTokens;
            Msa2OffloadHeadDim = raw.Msa2OffloadHeadDim;
            Msa2OffloadPageBytes = raw.Msa2OffloadPageBytes;
            KvQuantKindCount = raw.KvQuantKindCount;
            PageLeaseKindCount = raw.PageLeaseKindCount;
            WaitOutcomeCount = raw.WaitOutcomeCount;
            StopReasonCount = raw.StopReasonCount;
            PreemptionPolicyCount = raw.PreemptionPolicyCount;
            DisaggRoleCount = raw.DisaggRoleCount;
            PipelineKindCount = raw.PipelineKindCount;
            ServingAttnStrategyCount = raw.ServingAttnStrategyCount;
            PubUseSymbolCount = raw.PubUseSymbolCount;
        }
    }

    /// <summary>Block pool statistics returned by `PagedKvPool.Stats()`.</summary>
    public readonly struct PoolBlockStats
    {
        public readonly uint Total;
        public readonly uint Free;
        public readonly uint Pinned;

        public PoolBlockStats(uint total, uint free, uint pinned)
        {
            Total = total;
            Free = free;
            Pinned = pinned;
        }
    }

    /// <summary>KV cache page statistics returned by `KvCacheManager.Stats()`.</summary>
    public readonly struct KvCachePageStats
    {
        public readonly uint Free;
        public readonly uint Used;
        public readonly uint Pinned;

        public KvCachePageStats(uint free, uint used, uint pinned)
        {
            Free = free;
            Used = used;
            Pinned = pinned;
        }
    }

    /// <summary>Owned K/V page tensor pair returned by `KvCacheManager.ReadPageTensors()`.</summary>
    public readonly struct KvPageTensorPair : IDisposable
    {
        public readonly Tensor K;
        public readonly Tensor V;

        public KvPageTensorPair(Tensor k, Tensor v)
        {
            K = k;
            V = v;
        }

        public void Dispose()
        {
            K?.Dispose();
            V?.Dispose();
        }
    }

    /// <summary>Preemption plan returned by `PreemptionCoordinator.PlanPreemptions()`.</summary>
    public readonly struct PreemptionPlan
    {
        public readonly PreemptionAction[] Actions;
        public readonly uint ReclaimedPages;

        public PreemptionPlan(PreemptionAction[] actions, uint reclaimedPages)
        {
            Actions = actions;
            ReclaimedPages = reclaimedPages;
        }
    }

    /// <summary>Summary returned by `LockFreeHdrHistogram.Summary()`.</summary>
    public readonly struct HdrHistogramSummary
    {
        public readonly ulong Count;
        public readonly double MeanUs;
        public readonly MinMaxUs MinMax;

        public HdrHistogramSummary(ulong count, double meanUs, MinMaxUs minMax)
        {
            Count = count;
            MeanUs = meanUs;
            MinMax = minMax;
        }
    }

    /// <summary>Counter summary returned by `BoundedTelemetryRing.Stats()`.</summary>
    public readonly struct TelemetryRingStats
    {
        public readonly ulong Enqueued;
        public readonly ulong Dropped;
        public readonly ulong LastDropIter;

        public TelemetryRingStats(ulong enqueued, ulong dropped, ulong lastDropIter)
        {
            Enqueued = enqueued;
            Dropped = dropped;
            LastDropIter = lastDropIter;
        }
    }

    /// <summary>Execution result returned by `PipelineRegistry.ExecuteTensor()`.</summary>
    public readonly struct PipelineExecutionResult
    {
        public readonly ServeResponseInfo Info;
        public readonly uint[] GeneratedTokens;

        public PipelineExecutionResult(ServeResponseInfo info, uint[] generatedTokens)
        {
            Info = info;
            GeneratedTokens = generatedTokens;
        }
    }

    /// <summary>Managed snapshot of `SynopServeCalibrationMetrics` (56B C99 POD).</summary>
    public readonly struct CalibrationMetrics
    {
        public readonly ulong SampleCount;
        public readonly double Accuracy;
        public readonly double MeanConfidence;
        public readonly double Ece;
        public readonly double Mce;
        public readonly double BrierScore;
        public readonly double Nll;

        internal CalibrationMetrics(SynopServeCalibrationMetrics raw)
        {
            SampleCount = raw.SampleCount;
            Accuracy = raw.Accuracy;
            MeanConfidence = raw.MeanConfidence;
            Ece = raw.Ece;
            Mce = raw.Mce;
            BrierScore = raw.BrierScore;
            Nll = raw.Nll;
        }
    }

    /// <summary>Managed snapshot of `SynopServeDecisionSummary` (48B C99 POD).</summary>
    public readonly struct DecisionSummary
    {
        public readonly ulong BestIndex;
        public readonly double Confidence;
        public readonly double Margin;
        public readonly double Entropy;
        public readonly double NormalizedEntropy;
        public readonly double ExpectedScore;

        internal DecisionSummary(SynopServeDecisionSummary raw)
        {
            BestIndex = raw.BestIndex;
            Confidence = raw.Confidence;
            Margin = raw.Margin;
            Entropy = raw.Entropy;
            NormalizedEntropy = raw.NormalizedEntropy;
            ExpectedScore = raw.ExpectedScore;
        }
    }

    /// <summary>Result returned by `ServeRuntime.ScoreDecisionCandidates()`.</summary>
    public readonly struct DecisionScoreResult
    {
        public readonly double[] Probabilities;
        public readonly DecisionSummary Summary;

        public DecisionScoreResult(double[] probabilities, DecisionSummary summary)
        {
            Probabilities = probabilities;
            Summary = summary;
        }
    }

    /// <summary>Managed snapshot of `SynopServeEscalationResult` (32B C99 POD).</summary>
    public readonly struct EscalationResult
    {
        public readonly bool FastAccepted;
        public readonly EscalationReasonFlags Reasons;
        public readonly double Confidence;
        public readonly double Margin;
        public readonly double NormalizedEntropy;

        internal EscalationResult(SynopServeEscalationResult raw)
        {
            FastAccepted = raw.FastAccepted != 0;
            Reasons = (EscalationReasonFlags)raw.ReasonBits;
            Confidence = raw.Confidence;
            Margin = raw.Margin;
            NormalizedEntropy = raw.NormalizedEntropy;
        }
    }

    // ============================================================================
    // Internal UTF-8 Marshaling Helpers
    // ============================================================================

    internal static class ServeUtf8Helpers
    {
        internal static byte[] EncodeNullTerminated(string value)
        {
            int byteCount = value.Length > 0 ? Encoding.UTF8.GetByteCount(value) : 0;
            byte[] buf = new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(value, buf);
            return buf;
        }
    }

    // ============================================================================
    // 1. Monotonic Clock, SamplingParams & Free Functions
    // ============================================================================

    /// <summary>Static entry points for Layer 5 `synop-serve` free functions and catalog.</summary>
    public static class ServeRuntime
    {
        public static ulong MonotonicNowNs()
        {
            return NativeMethodsServe.synop_serve_monotonic_now_ns();
        }

        public static unsafe SynopResult<SamplingParams> SamplingParamsGreedy(uint maxNewTokens)
        {
            SynopServeSamplingParamsNative raw = default;
            uint st = NativeMethodsServe.synop_serve_sampling_params_greedy(maxNewTokens, &raw);
            return st == 0u
                ? SynopResult<SamplingParams>.Ok(SamplingParams.FromNative(raw))
                : SynopResult<SamplingParams>.FromLastError(st);
        }

        public static unsafe SynopResult<SamplingParams> SamplingParamsStochastic(
            ulong seed = 42UL,
            float temperature = 1.0f,
            uint topK = 0u,
            float topP = 1.0f,
            uint maxNewTokens = 64u,
            float minP = 0.0f,
            float repetitionPenalty = 1.0f)
        {
            SynopServeSamplingParamsNative raw = default;
            uint st = NativeMethodsServe.synop_serve_sampling_params_stochastic(
                seed, temperature, topK, topP, maxNewTokens, minP, repetitionPenalty, &raw
            );
            return st == 0u
                ? SynopResult<SamplingParams>.Ok(SamplingParams.FromNative(raw))
                : SynopResult<SamplingParams>.FromLastError(st);
        }

        public static unsafe SynopResult<bool> ValidateSamplingParams(in SamplingParams samplingParams)
        {
            SynopServeSamplingParamsNative raw = samplingParams.ToNative();
            byte isGreedy = 0;
            uint st = NativeMethodsServe.synop_serve_sampling_params_validate(&raw, &isGreedy);
            return st == 0u
                ? SynopResult<bool>.Ok(isGreedy != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public static unsafe SynopUnitResult ApplyNoRepeatNgram(
            Span<float> logits,
            ReadOnlySpan<uint> historyTokens,
            uint ngramSize)
        {
            fixed (float* pLogits = logits)
            fixed (uint* pHistory = historyTokens)
            {
                uint st = NativeMethodsServe.synop_serve_apply_no_repeat_ngram(
                    pLogits, (nuint)logits.Length, pHistory, (nuint)historyTokens.Length, ngramSize
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<TokenBudgetPlanner> DefaultTokenBudgetPlanner()
        {
            SynopServeTokenBudgetPlannerNative raw = default;
            uint st = NativeMethodsServe.synop_serve_token_budget_planner_default(&raw);
            return st == 0u
                ? SynopResult<TokenBudgetPlanner>.Ok(TokenBudgetPlanner.FromNative(raw))
                : SynopResult<TokenBudgetPlanner>.FromLastError(st);
        }

        public static unsafe SynopResult<DisaggConfig> DefaultDisaggConfig(
            DisaggRole role = DisaggRole.Hybrid,
            uint localPeerId = 1u,
            bool enableLayerwisePipeline = true)
        {
            SynopServeDisaggConfigNative raw = default;
            uint st = NativeMethodsServe.synop_serve_disagg_config_default(
                (uint)role, localPeerId, enableLayerwisePipeline, &raw
            );
            return st == 0u
                ? SynopResult<DisaggConfig>.Ok(DisaggConfig.FromNative(raw))
                : SynopResult<DisaggConfig>.FromLastError(st);
        }

        public static unsafe SynopResult<CoalescedPageRun[]> CoalescePageRuns(
            ReadOnlySpan<uint> srcPages,
            ReadOnlySpan<uint> dstPages,
            ulong pageBytes)
        {
            if (srcPages.Length != dstPages.Length)
            {
                return SynopResult<CoalescedPageRun[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "srcPages and dstPages must have equal length"
                );
            }

            nuint needed = 0;
            fixed (uint* pSrc = srcPages)
            fixed (uint* pDst = dstPages)
            {
                uint st = NativeMethodsServe.synop_serve_disagg_coalesce_page_runs(
                    pSrc, pDst, (nuint)srcPages.Length, pageBytes, null, 0, &needed
                );
                if (st != 0u)
                {
                    return SynopResult<CoalescedPageRun[]>.FromLastError(st);
                }

                int count = checked((int)needed);
                if (count == 0)
                {
                    return SynopResult<CoalescedPageRun[]>.Ok(Array.Empty<CoalescedPageRun>());
                }

                SynopServeCoalescedPageRunNative[] nativeRuns = new SynopServeCoalescedPageRunNative[count];
                fixed (SynopServeCoalescedPageRunNative* pRuns = nativeRuns)
                {
                    st = NativeMethodsServe.synop_serve_disagg_coalesce_page_runs(
                        pSrc, pDst, (nuint)srcPages.Length, pageBytes, pRuns, (nuint)count, &needed
                    );
                    if (st != 0u)
                    {
                        return SynopResult<CoalescedPageRun[]>.FromLastError(st);
                    }
                }

                int actual = checked((int)needed);
                if (actual > count)
                {
                    actual = count;
                }
                CoalescedPageRun[] result = new CoalescedPageRun[actual];
                for (int i = 0; i < actual; i++)
                {
                    result[i] = new CoalescedPageRun(nativeRuns[i]);
                }
                return SynopResult<CoalescedPageRun[]>.Ok(result);
            }
        }

        public static unsafe SynopResult<ServeCatalogInfo> Catalog()
        {
            SynopServeCatalogInfoNative raw = default;
            uint st = NativeMethodsServe.synop_serve_catalog(&raw);
            return st == 0u
                ? SynopResult<ServeCatalogInfo>.Ok(new ServeCatalogInfo(raw))
                : SynopResult<ServeCatalogInfo>.FromLastError(st);
        }

        // --- 8. Calibrated Decision Scoring, Statistical Calibration & Escalation Gate ---

        public static unsafe SynopResult<DecisionScoreResult> ScoreDecisionCandidates(
            ReadOnlySpan<double> rawLogScores,
            double temperature = 1.0,
            ReadOnlySpan<double> ordinalLevels = default)
        {
            if (!ordinalLevels.IsEmpty && ordinalLevels.Length != rawLogScores.Length)
            {
                return SynopResult<DecisionScoreResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "ordinalLevels length must match rawLogScores length"
                );
            }
            double[] probs = rawLogScores.Length > 0
                ? new double[rawLogScores.Length]
                : Array.Empty<double>();
            SynopServeDecisionSummary raw = default;
            fixed (double* pScores = rawLogScores)
            fixed (double* pOrd = ordinalLevels)
            fixed (double* pProbs = probs)
            {
                uint st = NativeMethodsServe.synop_serve_score_decision_candidates(
                    pScores,
                    (nuint)rawLogScores.Length,
                    temperature,
                    ordinalLevels.IsEmpty ? null : pOrd,
                    pProbs,
                    &raw
                );
                return st == 0u
                    ? SynopResult<DecisionScoreResult>.Ok(new DecisionScoreResult(probs, new DecisionSummary(raw)))
                    : SynopResult<DecisionScoreResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<CalibrationMetrics> ComputeCalibrationMetrics(
            ReadOnlySpan<double> probsFlat,
            nuint numSamples,
            nuint numClasses,
            ReadOnlySpan<nuint> targets,
            nuint numBins = 10)
        {
            if (numClasses > 0 && (ulong)numSamples > ulong.MaxValue / (ulong)numClasses)
            {
                return SynopResult<CalibrationMetrics>.Err(
                    SynopStatus.ErrInvalidArg,
                    "numSamples * numClasses overflow"
                );
            }
            if ((ulong)numSamples * (ulong)numClasses != (ulong)probsFlat.Length ||
                (ulong)targets.Length != (ulong)numSamples)
            {
                return SynopResult<CalibrationMetrics>.Err(
                    SynopStatus.ErrInvalidArg,
                    "compute_calibration_metrics shape mismatch"
                );
            }
            SynopServeCalibrationMetrics raw = default;
            fixed (double* pProbs = probsFlat)
            fixed (nuint* pTargets = targets)
            {
                uint st = NativeMethodsServe.synop_serve_compute_calibration_metrics(
                    pProbs,
                    numSamples,
                    numClasses,
                    pTargets,
                    numBins,
                    &raw
                );
                return st == 0u
                    ? SynopResult<CalibrationMetrics>.Ok(new CalibrationMetrics(raw))
                    : SynopResult<CalibrationMetrics>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<double> FitTemperatureNewton(
            ReadOnlySpan<double> logitsFlat,
            nuint numSamples,
            nuint numClasses,
            ReadOnlySpan<nuint> targets,
            nuint maxIters = 64)
        {
            if (numClasses > 0 && (ulong)numSamples > ulong.MaxValue / (ulong)numClasses)
            {
                return SynopResult<double>.Err(
                    SynopStatus.ErrInvalidArg,
                    "numSamples * numClasses overflow"
                );
            }
            if ((ulong)numSamples * (ulong)numClasses != (ulong)logitsFlat.Length ||
                (ulong)targets.Length != (ulong)numSamples)
            {
                return SynopResult<double>.Err(
                    SynopStatus.ErrInvalidArg,
                    "fit_temperature_newton shape mismatch"
                );
            }
            double temperature = 0.0;
            fixed (double* pLogits = logitsFlat)
            fixed (nuint* pTargets = targets)
            {
                uint st = NativeMethodsServe.synop_serve_fit_temperature_newton(
                    pLogits,
                    numSamples,
                    numClasses,
                    pTargets,
                    maxIters,
                    &temperature
                );
                return st == 0u
                    ? SynopResult<double>.Ok(temperature)
                    : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<EscalationResult> EvaluateEscalationGate(
            ReadOnlySpan<double> probs,
            double minConfidence = 0.75,
            double minMargin = 0.20,
            double maxNormalizedEntropy = 0.60)
        {
            SynopServeEscalationResult raw = default;
            fixed (double* pProbs = probs)
            {
                uint st = NativeMethodsServe.synop_serve_evaluate_escalation_gate(
                    pProbs,
                    (nuint)probs.Length,
                    minConfidence,
                    minMargin,
                    maxNormalizedEntropy,
                    &raw
                );
                return st == 0u
                    ? SynopResult<EscalationResult>.Ok(new EscalationResult(raw))
                    : SynopResult<EscalationResult>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<nuint> RecurrentKvEffectiveSlots(
            RecurrentKvCacheMode mode,
            nuint maxLoops)
        {
            nuint slots = 0;
            uint st = NativeMethodsServe.synop_serve_recurrent_kv_effective_slots(
                (uint)mode,
                maxLoops,
                &slots
            );
            return st == 0u
                ? SynopResult<nuint>.Ok(slots)
                : SynopResult<nuint>.FromLastError(st);
        }

        public static unsafe SynopResult<nuint> SubCubicDyadicEvictionOrderInto(
            nuint numGroups,
            Span<nuint> outOrder)
        {
            nuint outLen = 0;
            fixed (nuint* pOrder = outOrder)
            {
                uint st = NativeMethodsServe.synop_subcubic_dyadic_eviction_order(
                    numGroups,
                    outOrder.IsEmpty ? null : pOrder,
                    (nuint)outOrder.Length,
                    &outLen
                );
                return st == 0u
                    ? SynopResult<nuint>.Ok(outLen)
                    : SynopResult<nuint>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<nuint[]> SubCubicDyadicEvictionOrder(nuint numGroups)
        {
            if (numGroups == 0)
            {
                nuint zeroLen = 0;
                uint stZero = NativeMethodsServe.synop_subcubic_dyadic_eviction_order(0, null, 0, &zeroLen);
                return stZero == 0u
                    ? SynopResult<nuint[]>.Ok(Array.Empty<nuint>())
                    : SynopResult<nuint[]>.FromLastError(stZero);
            }
            if (numGroups > (nuint)int.MaxValue)
            {
                return SynopResult<nuint[]>.Err(SynopStatus.ErrInvalidArg, "numGroups exceeds int range");
            }
            int cap = checked((int)numGroups);
            nuint[] order = new nuint[cap];
            nuint outLen = 0;
            fixed (nuint* pOrder = order)
            {
                uint st = NativeMethodsServe.synop_subcubic_dyadic_eviction_order(
                    numGroups,
                    pOrder,
                    numGroups,
                    &outLen
                );
                if (st != 0u)
                {
                    return SynopResult<nuint[]>.FromLastError(st);
                }
            }
            int actual = checked((int)outLen);
            if (actual != order.Length)
            {
                Array.Resize(ref order, actual);
            }
            return SynopResult<nuint[]>.Ok(order);
        }
    }

    // ============================================================================
    // 2. Decoding, Grammar FSM & Streaming Detokenizer RAII Handles (5 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeStopCriteriaHandle`.</summary>
    public sealed class StopCriteriaEvaluator : IDisposable
    {
        private IntPtr _handle;

        internal StopCriteriaEvaluator(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~StopCriteriaEvaluator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_stop_criteria_free(h);
            }
        }

        public static unsafe SynopResult<StopCriteriaEvaluator> Create(
            ReadOnlySpan<uint> eosTokenIds,
            uint maxNewTokens,
            uint minNewTokens = 0u)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pEos = eosTokenIds)
            {
                uint st = NativeMethodsServe.synop_serve_stop_criteria_new(
                    pEos, (nuint)eosTokenIds.Length, maxNewTokens, minNewTokens, &raw
                );
                return st == 0u
                    ? SynopResult<StopCriteriaEvaluator>.Ok(new StopCriteriaEvaluator(raw))
                    : SynopResult<StopCriteriaEvaluator>.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddStopSequence(ReadOnlySpan<uint> seqTokens)
        {
            fixed (uint* pSeq = seqTokens)
            {
                uint st = NativeMethodsServe.synop_serve_stop_criteria_add_sequence(
                    _handle, pSeq, (nuint)seqTokens.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<StopReason> Evaluate(
            ReadOnlySpan<uint> prevGenerated,
            uint newToken,
            uint newGeneratedLen,
            bool grammarAccept = false)
        {
            uint tag = 0;
            fixed (uint* pPrev = prevGenerated)
            {
                uint st = NativeMethodsServe.synop_serve_stop_criteria_evaluate(
                    _handle,
                    pPrev,
                    (nuint)prevGenerated.Length,
                    newToken,
                    newGeneratedLen,
                    grammarAccept,
                    &tag
                );
                return st == 0u
                    ? SynopResult<StopReason>.Ok((StopReason)tag)
                    : SynopResult<StopReason>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeGrammarFsmHandle`.</summary>
    public sealed class GrammarBitmaskFsm : IDisposable
    {
        private IntPtr _handle;

        internal GrammarBitmaskFsm(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GrammarBitmaskFsm()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_grammar_fsm_free(h);
            }
        }

        public static unsafe SynopResult<GrammarBitmaskFsm> FromAllowedTokens(
            uint vocabSize,
            ReadOnlySpan<uint> allowedTokens)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pAllowed = allowedTokens)
            {
                uint st = NativeMethodsServe.synop_serve_grammar_fsm_from_allowed(
                    vocabSize, pAllowed, (nuint)allowedTokens.Length, &raw
                );
                return st == 0u
                    ? SynopResult<GrammarBitmaskFsm>.Ok(new GrammarBitmaskFsm(raw))
                    : SynopResult<GrammarBitmaskFsm>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> ApplyMask(
            Span<float> logits,
            uint stateId = 0u,
            ulong seqId = 1UL)
        {
            uint allowedCount = 0;
            fixed (float* pLogits = logits)
            {
                uint st = NativeMethodsServe.synop_serve_grammar_fsm_apply_mask(
                    _handle, seqId, stateId, pLogits, (nuint)logits.Length, &allowedCount
                );
                return st == 0u
                    ? SynopResult<uint>.Ok(allowedCount)
                    : SynopResult<uint>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeLogitProcessorChainHandle`.</summary>
    public sealed class LogitProcessorChain : IDisposable
    {
        private IntPtr _handle;

        internal LogitProcessorChain(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~LogitProcessorChain()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_logit_chain_free(h);
            }
        }

        public static unsafe SynopResult<LogitProcessorChain> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_logit_chain_new(&raw);
            return st == 0u
                ? SynopResult<LogitProcessorChain>.Ok(new LogitProcessorChain(raw))
                : SynopResult<LogitProcessorChain>.FromLastError(st);
        }

        public SynopUnitResult AddNoRepeatNgram(uint ngramSize)
        {
            uint st = NativeMethodsServe.synop_serve_logit_chain_add_no_repeat_ngram(_handle, ngramSize);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddTypicalWarper(float mass = 0.9f, uint minTokensToKeep = 1u)
        {
            uint st = NativeMethodsServe.synop_serve_logit_chain_add_typical_warper(
                _handle, mass, minTokensToKeep
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddEtaWarper(float epsilon = 3e-4f, uint minTokensToKeep = 1u)
        {
            uint st = NativeMethodsServe.synop_serve_logit_chain_add_eta_warper(
                _handle, epsilon, minTokensToKeep
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult AddEpsilonWarper(float epsilon = 3e-4f, uint minTokensToKeep = 1u)
        {
            uint st = NativeMethodsServe.synop_serve_logit_chain_add_epsilon_warper(
                _handle, epsilon, minTokensToKeep
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<nuint> StageCount()
        {
            nuint count = 0;
            uint st = NativeMethodsServe.synop_serve_logit_chain_stage_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopUnitResult Process(
            Span<float> logits,
            in SamplingParams samplingParams,
            ReadOnlySpan<uint> historyTokens = default,
            ulong seqId = 1UL,
            GrammarBitmaskFsm? grammar = null,
            uint grammarStateId = 0u)
        {
            SynopServeSamplingParamsNative nativeParams = samplingParams.ToNative();
            IntPtr grammarHandle = grammar != null ? grammar.RawHandle : IntPtr.Zero;
            fixed (float* pLogits = logits)
            fixed (uint* pHistory = historyTokens)
            {
                uint st = NativeMethodsServe.synop_serve_logit_chain_process(
                    _handle,
                    seqId,
                    pHistory,
                    (nuint)historyTokens.Length,
                    &nativeParams,
                    grammarHandle,
                    grammarStateId,
                    pLogits,
                    (nuint)logits.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeTokenSamplerHandle`.</summary>
    public sealed class StatelessTokenSampler : IDisposable
    {
        private IntPtr _handle;

        internal StatelessTokenSampler(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~StatelessTokenSampler()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_token_sampler_free(h);
            }
        }

        public static unsafe SynopResult<StatelessTokenSampler> Create(ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_token_sampler_new(seed, &raw);
            return st == 0u
                ? SynopResult<StatelessTokenSampler>.Ok(new StatelessTokenSampler(raw))
                : SynopResult<StatelessTokenSampler>.FromLastError(st);
        }

        public unsafe SynopResult<SampledTokenInfo> SampleStep(
            ReadOnlySpan<float> logits,
            in SamplingParams samplingParams,
            ulong seqId = 1UL,
            ulong stepIndex = 0UL,
            uint generatedLen = 0u,
            float prevCumLogprob = 0.0f,
            ReadOnlySpan<uint> historyTokens = default,
            ReadOnlySpan<uint> eosTokenIds = default,
            GrammarBitmaskFsm? grammar = null,
            uint grammarStateId = 0u)
        {
            SynopServeSamplingParamsNative nativeParams = samplingParams.ToNative();
            SynopServeSampledTokenInfoNative outInfo = default;
            IntPtr grammarHandle = grammar != null ? grammar.RawHandle : IntPtr.Zero;
            fixed (float* pLogits = logits)
            fixed (uint* pHistory = historyTokens)
            fixed (uint* pEos = eosTokenIds)
            {
                uint st = NativeMethodsServe.synop_serve_token_sampler_step(
                    _handle,
                    pLogits,
                    (nuint)logits.Length,
                    &nativeParams,
                    seqId,
                    stepIndex,
                    generatedLen,
                    prevCumLogprob,
                    pHistory,
                    (nuint)historyTokens.Length,
                    pEos,
                    (nuint)eosTokenIds.Length,
                    grammarHandle,
                    grammarStateId,
                    &outInfo
                );
                return st == 0u
                    ? SynopResult<SampledTokenInfo>.Ok(new SampledTokenInfo(outInfo))
                    : SynopResult<SampledTokenInfo>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeDetokenizerHandle`.</summary>
    public sealed class ByteVocabDetokenizer : IDisposable
    {
        private IntPtr _handle;

        internal ByteVocabDetokenizer(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ByteVocabDetokenizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_detokenizer_free(h);
            }
        }

        public static unsafe SynopResult<ByteVocabDetokenizer> Create(
            ReadOnlySpan<string> vocabEntries,
            ReadOnlySpan<uint> specialIds = default)
        {
            int count = vocabEntries.Length;
            GCHandle[] pinnedEntries = count > 0 ? new GCHandle[count] : Array.Empty<GCHandle>();
            IntPtr[] ptrs = count > 0 ? new IntPtr[count] : Array.Empty<IntPtr>();
            nuint[] lens = count > 0 ? new nuint[count] : Array.Empty<nuint>();
            int pinnedCount = 0;

            try
            {
                for (int i = 0; i < count; i++)
                {
                    string entry = vocabEntries[i];
                    if (entry == null)
                    {
                        return SynopResult<ByteVocabDetokenizer>.Err(
                            SynopStatus.ErrNullPointer,
                            "vocabEntries element is null"
                        );
                    }
                    byte[] utf8 = entry.Length > 0 ? Encoding.UTF8.GetBytes(entry) : Array.Empty<byte>();
                    pinnedEntries[i] = GCHandle.Alloc(utf8, GCHandleType.Pinned);
                    pinnedCount++;
                    ptrs[i] = pinnedEntries[i].AddrOfPinnedObject();
                    lens[i] = (nuint)utf8.Length;
                }

                IntPtr raw = IntPtr.Zero;
                fixed (IntPtr* pPtrs = ptrs)
                fixed (nuint* pLens = lens)
                fixed (uint* pSpecial = specialIds)
                {
                    uint st = NativeMethodsServe.synop_serve_detokenizer_new(
                        count > 0 ? (byte**)pPtrs : null,
                        count > 0 ? pLens : null,
                        (nuint)count,
                        pSpecial,
                        (nuint)specialIds.Length,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<ByteVocabDetokenizer>.Ok(new ByteVocabDetokenizer(raw))
                        : SynopResult<ByteVocabDetokenizer>.FromLastError(st);
                }
            }
            finally
            {
                for (int i = 0; i < pinnedCount; i++)
                {
                    if (pinnedEntries[i].IsAllocated)
                    {
                        pinnedEntries[i].Free();
                    }
                }
            }
        }

        public unsafe SynopResult<string> PushToken(uint tokenId)
        {
            const int StackCap = 512;
            byte* stackBuf = stackalloc byte[StackCap];
            nuint len = 0;
            uint st = NativeMethodsServe.synop_serve_detokenizer_push_token(
                _handle, tokenId, stackBuf, (nuint)StackCap, &len
            );
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen > StackCap - 1)
            {
                byteLen = StackCap - 1;
            }
            string text = byteLen > 0 ? Encoding.UTF8.GetString(stackBuf, byteLen) : string.Empty;
            return SynopResult<string>.Ok(text);
        }

        public unsafe SynopResult<string> Flush()
        {
            const int StackCap = 512;
            byte* stackBuf = stackalloc byte[StackCap];
            nuint len = 0;
            uint st = NativeMethodsServe.synop_serve_detokenizer_flush(
                _handle, stackBuf, (nuint)StackCap, &len
            );
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen > StackCap - 1)
            {
                byteLen = StackCap - 1;
            }
            string text = byteLen > 0 ? Encoding.UTF8.GetString(stackBuf, byteLen) : string.Empty;
            return SynopResult<string>.Ok(text);
        }
    }

    // ============================================================================
    // 3. Paged KV Pool, KvCacheManager & 4-Tuple PrefixRadixCache (4 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeKvQuantDescHandle`.</summary>
    public sealed class KvBlockQuantDesc : IDisposable
    {
        private IntPtr _handle;

        internal KvBlockQuantDesc(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~KvBlockQuantDesc()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_kv_quant_desc_free(h);
            }
        }

        public static unsafe SynopResult<KvBlockQuantDesc> DenseF32(
            uint pageSizeTokens,
            uint numKvHeads,
            uint headDim,
            uint numLayers)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_kv_quant_desc_dense_f32(
                pageSizeTokens, numKvHeads, headDim, numLayers, &raw
            );
            return st == 0u
                ? SynopResult<KvBlockQuantDesc>.Ok(new KvBlockQuantDesc(raw))
                : SynopResult<KvBlockQuantDesc>.FromLastError(st);
        }

        public unsafe SynopResult<KvQuantDescInfo> Info()
        {
            SynopServeKvQuantDescInfoNative raw = default;
            uint st = NativeMethodsServe.synop_serve_kv_quant_desc_info(_handle, &raw);
            return st == 0u
                ? SynopResult<KvQuantDescInfo>.Ok(new KvQuantDescInfo(raw))
                : SynopResult<KvQuantDescInfo>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServePagedKvPoolHandle`.</summary>
    public sealed class PagedKvPool : IDisposable
    {
        private IntPtr _handle;

        internal PagedKvPool(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PagedKvPool()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_paged_kv_pool_free(h);
            }
        }

        public static unsafe SynopResult<PagedKvPool> Create(
            KvBlockQuantDesc quantDesc,
            uint totalBlocks)
        {
            if (quantDesc == null)
            {
                return SynopResult<PagedKvPool>.Err(SynopStatus.ErrNullPointer, "quantDesc is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_paged_kv_pool_new(
                quantDesc.RawHandle, totalBlocks, &raw
            );
            return st == 0u
                ? SynopResult<PagedKvPool>.Ok(new PagedKvPool(raw))
                : SynopResult<PagedKvPool>.FromLastError(st);
        }

        public unsafe SynopResult<PoolBlockStats> Stats()
        {
            uint total = 0;
            uint free = 0;
            uint pinned = 0;
            uint st = NativeMethodsServe.synop_serve_paged_kv_pool_stats(
                _handle, &total, &free, &pinned
            );
            return st == 0u
                ? SynopResult<PoolBlockStats>.Ok(new PoolBlockStats(total, free, pinned))
                : SynopResult<PoolBlockStats>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServePrefixRadixCacheHandle`.</summary>
    public sealed class PrefixRadixCache : IDisposable
    {
        private IntPtr _handle;

        internal PrefixRadixCache(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PrefixRadixCache()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_prefix_radix_cache_free(h);
            }
        }

        public static unsafe SynopResult<PrefixRadixCache> Create(
            PagedKvPool pool,
            KvBlockQuantDesc quantDesc,
            uint maxCachedPages)
        {
            if (pool == null)
            {
                return SynopResult<PrefixRadixCache>.Err(SynopStatus.ErrNullPointer, "pool is null");
            }
            if (quantDesc == null)
            {
                return SynopResult<PrefixRadixCache>.Err(SynopStatus.ErrNullPointer, "quantDesc is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_prefix_radix_cache_new(
                pool.RawHandle, quantDesc.RawHandle, maxCachedPages, &raw
            );
            return st == 0u
                ? SynopResult<PrefixRadixCache>.Ok(new PrefixRadixCache(raw))
                : SynopResult<PrefixRadixCache>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> InsertPromptPages(
            ReadOnlySpan<uint> promptTokens,
            ulong adapterSlotId = 0UL,
            ReadOnlySpan<byte> mmHash = default)
        {
            ulong inserted = 0;
            fixed (uint* pPrompt = promptTokens)
            fixed (byte* pHash = mmHash)
            {
                uint st = NativeMethodsServe.synop_serve_prefix_radix_insert_pages(
                    _handle,
                    pPrompt,
                    (nuint)promptTokens.Length,
                    adapterSlotId,
                    pHash,
                    (nuint)mmHash.Length,
                    &inserted
                );
                return st == 0u
                    ? SynopResult<ulong>.Ok(inserted)
                    : SynopResult<ulong>.FromLastError(st);
            }
        }

        public unsafe SynopResult<PrefixMatchInfo> MatchPrefix(
            ReadOnlySpan<uint> promptTokens,
            ulong adapterSlotId = 0UL,
            ReadOnlySpan<byte> mmHash = default)
        {
            SynopServePrefixMatchInfoNative raw = default;
            fixed (uint* pPrompt = promptTokens)
            fixed (byte* pHash = mmHash)
            {
                uint st = NativeMethodsServe.synop_serve_prefix_radix_match(
                    _handle,
                    pPrompt,
                    (nuint)promptTokens.Length,
                    adapterSlotId,
                    pHash,
                    (nuint)mmHash.Length,
                    &raw
                );
                return st == 0u
                    ? SynopResult<PrefixMatchInfo>.Ok(new PrefixMatchInfo(raw))
                    : SynopResult<PrefixMatchInfo>.FromLastError(st);
            }
        }

        public unsafe SynopResult<PrefixCacheMetrics> Metrics()
        {
            SynopServePrefixCacheMetricsNative raw = default;
            uint st = NativeMethodsServe.synop_serve_prefix_radix_metrics(_handle, &raw);
            return st == 0u
                ? SynopResult<PrefixCacheMetrics>.Ok(new PrefixCacheMetrics(raw))
                : SynopResult<PrefixCacheMetrics>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeKvCacheManagerHandle`.</summary>
    public sealed class KvCacheManager : IDisposable
    {
        private IntPtr _handle;

        internal KvCacheManager(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~KvCacheManager()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_kv_cache_manager_free(h);
            }
        }

        public static unsafe SynopResult<KvCacheManager> Create(
            PagedKvPool pool,
            KvBlockQuantDesc quantDesc)
        {
            if (pool == null)
            {
                return SynopResult<KvCacheManager>.Err(SynopStatus.ErrNullPointer, "pool is null");
            }
            if (quantDesc == null)
            {
                return SynopResult<KvCacheManager>.Err(SynopStatus.ErrNullPointer, "quantDesc is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_kv_cache_manager_new(
                pool.RawHandle, quantDesc.RawHandle, &raw
            );
            return st == 0u
                ? SynopResult<KvCacheManager>.Ok(new KvCacheManager(raw))
                : SynopResult<KvCacheManager>.FromLastError(st);
        }

        public unsafe SynopResult<KvCachePageStats> Stats()
        {
            uint free = 0;
            uint used = 0;
            uint pinned = 0;
            uint st = NativeMethodsServe.synop_serve_kv_cache_manager_stats(
                _handle, &free, &used, &pinned
            );
            return st == 0u
                ? SynopResult<KvCachePageStats>.Ok(new KvCachePageStats(free, used, pinned))
                : SynopResult<KvCachePageStats>.FromLastError(st);
        }

        public SynopUnitResult AllocateSequence(ulong reqId, ulong seqId, uint initialPages)
        {
            uint st = NativeMethodsServe.synop_serve_kv_cache_allocate_sequence(
                _handle, reqId, seqId, initialPages
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult SetSequenceTokenLen(ulong seqId, uint tokenLen)
        {
            uint st = NativeMethodsServe.synop_serve_kv_cache_set_token_len(
                _handle, seqId, tokenLen
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<uint> WritePageTensors(
            ulong seqId,
            uint logicalPageIdx,
            Tensor kPage,
            Tensor vPage)
        {
            if (kPage == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "kPage is null");
            }
            if (vPage == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "vPage is null");
            }
            uint blockId = 0;
            uint st = NativeMethodsServe.synop_serve_kv_cache_write_page_tensors(
                _handle, seqId, logicalPageIdx, kPage.RawHandle, vPage.RawHandle, &blockId
            );
            return st == 0u
                ? SynopResult<uint>.Ok(blockId)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<KvPageTensorPair?> ReadPageTensors(
            ulong seqId,
            uint logicalPageIdx)
        {
            IntPtr kRaw = IntPtr.Zero;
            IntPtr vRaw = IntPtr.Zero;
            byte found = 0;
            uint st = NativeMethodsServe.synop_serve_kv_cache_read_page_tensors(
                _handle, seqId, logicalPageIdx, &kRaw, &vRaw, &found
            );
            if (st != 0u)
            {
                return SynopResult<KvPageTensorPair?>.FromLastError(st);
            }
            if (found == 0)
            {
                return SynopResult<KvPageTensorPair?>.Ok(null);
            }
            return SynopResult<KvPageTensorPair?>.Ok(
                new KvPageTensorPair(new Tensor(kRaw), new Tensor(vRaw))
            );
        }

        public unsafe SynopResult<KvRewindInfo> RewindSequencePages(
            ulong seqId,
            uint newTokenLen)
        {
            SynopServeKvRewindInfoNative raw = default;
            uint st = NativeMethodsServe.synop_serve_kv_cache_rewind_sequence(
                _handle, seqId, newTokenLen, &raw
            );
            return st == 0u
                ? SynopResult<KvRewindInfo>.Ok(new KvRewindInfo(raw))
                : SynopResult<KvRewindInfo>.FromLastError(st);
        }

        public unsafe SynopResult<uint> FreeSequence(ulong seqId)
        {
            uint freed = 0;
            uint st = NativeMethodsServe.synop_serve_kv_cache_free_sequence(
                _handle, seqId, &freed
            );
            return st == 0u
                ? SynopResult<uint>.Ok(freed)
                : SynopResult<uint>.FromLastError(st);
        }
    }

    // ============================================================================
    // 4. Continuous Batching, Decode Buckets, Governance, Offload, State Pool, Preemption (7 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeSchedulerHandle`.</summary>
    public sealed class ContinuousBatchScheduler : IDisposable
    {
        private IntPtr _handle;

        internal ContinuousBatchScheduler(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ContinuousBatchScheduler()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_scheduler_free(h);
            }
        }

        public static unsafe SynopResult<ContinuousBatchScheduler> Create(
            TokenBudgetPlanner? planner = null,
            uint maxQueueDepth = 256u,
            uint defaultTenantQuota = 64u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st;
            if (planner.HasValue)
            {
                SynopServeTokenBudgetPlannerNative nativePlanner = planner.Value.ToNative();
                st = NativeMethodsServe.synop_serve_scheduler_new(
                    &nativePlanner, maxQueueDepth, defaultTenantQuota, &raw
                );
            }
            else
            {
                st = NativeMethodsServe.synop_serve_scheduler_new(
                    null, maxQueueDepth, defaultTenantQuota, &raw
                );
            }
            return st == 0u
                ? SynopResult<ContinuousBatchScheduler>.Ok(new ContinuousBatchScheduler(raw))
                : SynopResult<ContinuousBatchScheduler>.FromLastError(st);
        }

        public unsafe SynopResult<SubmittedIds> SubmitRequest(
            ReadOnlySpan<uint> promptTokens,
            uint maxNewTokens = 16u,
            uint tenantId = 1u,
            byte priority = 1)
        {
            SynopServeSubmittedIdsNative ids = default;
            fixed (uint* pPrompt = promptTokens)
            {
                uint st = NativeMethodsServe.synop_serve_scheduler_submit_request(
                    _handle,
                    pPrompt,
                    (nuint)promptTokens.Length,
                    maxNewTokens,
                    tenantId,
                    priority,
                    &ids
                );
                return st == 0u
                    ? SynopResult<SubmittedIds>.Ok(new SubmittedIds(ids))
                    : SynopResult<SubmittedIds>.FromLastError(st);
            }
        }

        public unsafe SynopResult<StepPlanInfo> PlanNextStep(
            uint availableKvPages = 64u,
            uint availableHostSwapPages = 64u,
            uint availableStateSlots = 64u)
        {
            SynopServeStepPlanInfoNative plan = default;
            uint st = NativeMethodsServe.synop_serve_scheduler_plan_next_step(
                _handle,
                availableKvPages,
                availableHostSwapPages,
                availableStateSlots,
                &plan
            );
            return st == 0u
                ? SynopResult<StepPlanInfo>.Ok(new StepPlanInfo(plan))
                : SynopResult<StepPlanInfo>.FromLastError(st);
        }

        public SynopUnitResult CommitStepProgress(
            ulong seqId,
            uint promptTokensAdvanced,
            uint decodeTokensAdded,
            uint allocatedKvPages,
            bool finished)
        {
            uint st = NativeMethodsServe.synop_serve_scheduler_commit_step_progress(
                _handle,
                seqId,
                promptTokensAdvanced,
                decodeTokensAdded,
                allocatedKvPages,
                finished
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<uint> ActiveSequenceCount()
        {
            uint count = 0;
            uint st = NativeMethodsServe.synop_serve_scheduler_active_sequence_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeDecodeBucketRunnerHandle`.</summary>
    public sealed class DecodeGraphBucketRunner : IDisposable
    {
        private IntPtr _handle;

        internal DecodeGraphBucketRunner(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DecodeGraphBucketRunner()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_decode_bucket_runner_free(h);
            }
        }

        public static unsafe SynopResult<DecodeGraphBucketRunner> Create(
            ReadOnlySpan<uint> buckets = default)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pBuckets = buckets)
            {
                uint st = NativeMethodsServe.synop_serve_decode_bucket_runner_new(
                    pBuckets, (nuint)buckets.Length, &raw
                );
                return st == 0u
                    ? SynopResult<DecodeGraphBucketRunner>.Ok(new DecodeGraphBucketRunner(raw))
                    : SynopResult<DecodeGraphBucketRunner>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint?> SelectBucket(uint actualBatch)
        {
            uint bucket = 0;
            byte found = 0;
            uint st = NativeMethodsServe.synop_serve_decode_bucket_select(
                _handle, actualBatch, &bucket, &found
            );
            if (st != 0u)
            {
                return SynopResult<uint?>.FromLastError(st);
            }
            return SynopResult<uint?>.Ok(found != 0 ? (uint?)bucket : null);
        }

        public SynopUnitResult MarkCaptured(uint bucket)
        {
            uint st = NativeMethodsServe.synop_serve_decode_bucket_mark_captured(_handle, bucket);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<DecodeBucketStats[]> SnapshotStats()
        {
            nuint needed = 0;
            uint st = NativeMethodsServe.synop_serve_decode_bucket_snapshot_stats(
                _handle, null, 0, &needed
            );
            if (st != 0u)
            {
                return SynopResult<DecodeBucketStats[]>.FromLastError(st);
            }

            int count = checked((int)needed);
            if (count == 0)
            {
                return SynopResult<DecodeBucketStats[]>.Ok(Array.Empty<DecodeBucketStats>());
            }

            SynopServeDecodeBucketStatsNative[] nativeStats = new SynopServeDecodeBucketStatsNative[count];
            fixed (SynopServeDecodeBucketStatsNative* pStats = nativeStats)
            {
                st = NativeMethodsServe.synop_serve_decode_bucket_snapshot_stats(
                    _handle, pStats, (nuint)count, &needed
                );
                if (st != 0u)
                {
                    return SynopResult<DecodeBucketStats[]>.FromLastError(st);
                }
            }

            int actual = checked((int)needed);
            if (actual > count)
            {
                actual = count;
            }
            DecodeBucketStats[] result = new DecodeBucketStats[actual];
            for (int i = 0; i < actual; i++)
            {
                result[i] = new DecodeBucketStats(nativeStats[i]);
            }
            return SynopResult<DecodeBucketStats[]>.Ok(result);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeGovernanceHandle`.</summary>
    public sealed class AdmissionGovernanceController : IDisposable
    {
        private IntPtr _handle;

        internal AdmissionGovernanceController(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~AdmissionGovernanceController()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_governance_free(h);
            }
        }

        public static unsafe SynopResult<AdmissionGovernanceController> Create(
            uint maxConcurrent = 64u,
            uint maxQueued = 256u,
            float maxKvUtilReject = 0.95f)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_governance_new(
                maxConcurrent, maxQueued, maxKvUtilReject, &raw
            );
            return st == 0u
                ? SynopResult<AdmissionGovernanceController>.Ok(new AdmissionGovernanceController(raw))
                : SynopResult<AdmissionGovernanceController>.FromLastError(st);
        }

        public SynopUnitResult SetTenantPolicy(
            ulong tenantId,
            uint maxInFlightReqs = 16u,
            ushort fairShareWeight = 100,
            byte priorityTier = 1)
        {
            uint st = NativeMethodsServe.synop_serve_governance_set_tenant_policy(
                _handle, tenantId, maxInFlightReqs, fairShareWeight, priorityTier
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<uint> CheckAndReserve(
            ulong tenantId,
            uint estKvPages,
            float curKvUtil,
            uint curQueued)
        {
            uint maxInFlight = 0;
            uint st = NativeMethodsServe.synop_serve_governance_check_and_reserve(
                _handle, tenantId, estKvPages, curKvUtil, curQueued, &maxInFlight
            );
            return st == 0u
                ? SynopResult<uint>.Ok(maxInFlight)
                : SynopResult<uint>.FromLastError(st);
        }

        public SynopUnitResult Release(ulong tenantId, uint relKvPages, ulong genTokens)
        {
            uint st = NativeMethodsServe.synop_serve_governance_release(
                _handle, tenantId, relKvPages, genTokens
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<ulong> FairnessPriorityScore(ulong tenantId, ulong waitUs)
        {
            ulong score = 0;
            uint st = NativeMethodsServe.synop_serve_governance_fairness_score(
                _handle, tenantId, waitUs, &score
            );
            return st == 0u
                ? SynopResult<ulong>.Ok(score)
                : SynopResult<ulong>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeOffloadPrefetcherHandle`.</summary>
    public sealed class OffloadedSparseKvPrefetcher : IDisposable
    {
        private IntPtr _handle;

        internal OffloadedSparseKvPrefetcher(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~OffloadedSparseKvPrefetcher()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_offload_prefetcher_free(h);
            }
        }

        public static unsafe SynopResult<OffloadedSparseKvPrefetcher> Create(
            uint blockTokens = 16u,
            uint headDim = 64u,
            uint hbmCacheCapacityPages = 16u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_offload_prefetcher_new(
                blockTokens, headDim, hbmCacheCapacityPages, &raw
            );
            return st == 0u
                ? SynopResult<OffloadedSparseKvPrefetcher>.Ok(new OffloadedSparseKvPrefetcher(raw))
                : SynopResult<OffloadedSparseKvPrefetcher>.FromLastError(st);
        }

        public unsafe SynopResult<uint> OffloadBlock(
            ushort layerIdx,
            uint blockId,
            ReadOnlySpan<float> values)
        {
            uint bytes = 0;
            fixed (float* pValues = values)
            {
                uint st = NativeMethodsServe.synop_serve_offload_prefetcher_offload_block(
                    _handle, layerIdx, blockId, pValues, (nuint)values.Length, &bytes
                );
                return st == 0u
                    ? SynopResult<uint>.Ok(bytes)
                    : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> ScheduleLookaheadPrefetch(
            ushort targetLayer,
            ReadOnlySpan<uint> blockIds)
        {
            uint prefetched = 0;
            fixed (uint* pIds = blockIds)
            {
                uint st = NativeMethodsServe.synop_serve_offload_prefetcher_schedule_lookahead(
                    _handle, targetLayer, pIds, (nuint)blockIds.Length, &prefetched
                );
                return st == 0u
                    ? SynopResult<uint>.Ok(prefetched)
                    : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<OffloadPrefetchStats> Stats()
        {
            SynopServeOffloadPrefetchStatsNative raw = default;
            uint st = NativeMethodsServe.synop_serve_offload_prefetcher_stats(_handle, &raw);
            return st == 0u
                ? SynopResult<OffloadPrefetchStats>.Ok(new OffloadPrefetchStats(raw))
                : SynopResult<OffloadPrefetchStats>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServePagedStatePoolHandle`.</summary>
    public sealed class PagedStatePool : IDisposable
    {
        private IntPtr _handle;

        internal PagedStatePool(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PagedStatePool()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_paged_state_pool_free(h);
            }
        }

        public static unsafe SynopResult<PagedStatePool> Create(uint maxSlots)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_paged_state_pool_new(maxSlots, &raw);
            return st == 0u
                ? SynopResult<PagedStatePool>.Ok(new PagedStatePool(raw))
                : SynopResult<PagedStatePool>.FromLastError(st);
        }

        public unsafe SynopResult<uint> AvailableSlots()
        {
            uint avail = 0;
            uint st = NativeMethodsServe.synop_serve_paged_state_pool_available(_handle, &avail);
            return st == 0u
                ? SynopResult<uint>.Ok(avail)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<StateSlotHandle> AllocateSsmSlot(
            ulong seqId,
            Tensor stateTensor,
            ulong seqPos = 0UL)
        {
            if (stateTensor == null)
            {
                return SynopResult<StateSlotHandle>.Err(SynopStatus.ErrNullPointer, "stateTensor is null");
            }
            SynopServeStateSlotHandleNative slot = default;
            uint st = NativeMethodsServe.synop_serve_paged_state_pool_alloc_ssm(
                _handle, seqId, stateTensor.RawHandle, seqPos, &slot
            );
            return st == 0u
                ? SynopResult<StateSlotHandle>.Ok(StateSlotHandle.FromNative(slot))
                : SynopResult<StateSlotHandle>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> CreateCowSnapshot(
            in StateSlotHandle slot,
            byte reasonFlags = 0)
        {
            SynopServeStateSlotHandleNative nativeSlot = slot.ToNative();
            ulong snapId = 0;
            uint st = NativeMethodsServe.synop_serve_paged_state_pool_cow_snapshot(
                _handle, &nativeSlot, reasonFlags, &snapId
            );
            return st == 0u
                ? SynopResult<ulong>.Ok(snapId)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopUnitResult FreeSlot(in StateSlotHandle slot)
        {
            SynopServeStateSlotHandleNative nativeSlot = slot.ToNative();
            uint st = NativeMethodsServe.synop_serve_paged_state_pool_free_slot(
                _handle, &nativeSlot
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeOnlineStateTableHandle`.</summary>
    public sealed class OnlineSequenceStateTable : IDisposable
    {
        private IntPtr _handle;

        internal OnlineSequenceStateTable(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~OnlineSequenceStateTable()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_online_state_table_free(h);
            }
        }

        public static unsafe SynopResult<OnlineSequenceStateTable> Create(PagedStatePool pool)
        {
            if (pool == null)
            {
                return SynopResult<OnlineSequenceStateTable>.Err(SynopStatus.ErrNullPointer, "pool is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_online_state_table_new(pool.RawHandle, &raw);
            return st == 0u
                ? SynopResult<OnlineSequenceStateTable>.Ok(new OnlineSequenceStateTable(raw))
                : SynopResult<OnlineSequenceStateTable>.FromLastError(st);
        }

        public SynopUnitResult RegisterSequence(
            ulong reqId,
            ulong seqId,
            Tensor stateTensor,
            ulong seqPos = 0UL)
        {
            if (stateTensor == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "stateTensor is null"));
            }
            uint st = NativeMethodsServe.synop_serve_online_state_table_register(
                _handle, reqId, seqId, stateTensor.RawHandle, seqPos
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult RemoveSequence(ulong seqId)
        {
            uint st = NativeMethodsServe.synop_serve_online_state_table_remove(_handle, seqId);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServePreemptionCoordHandle`.</summary>
    public sealed class PreemptionCoordinator : IDisposable
    {
        private IntPtr _handle;

        internal PreemptionCoordinator(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PreemptionCoordinator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_preemption_coord_free(h);
            }
        }

        public static unsafe SynopResult<PreemptionCoordinator> Create(
            PreemptionPolicy policy = PreemptionPolicy.AdaptiveRecomputeOrSwap,
            uint swapRecomputeTokenThreshold = 512u,
            uint watermarkPages = 4u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_preemption_coord_new(
                (uint)policy, swapRecomputeTokenThreshold, watermarkPages, &raw
            );
            return st == 0u
                ? SynopResult<PreemptionCoordinator>.Ok(new PreemptionCoordinator(raw))
                : SynopResult<PreemptionCoordinator>.FromLastError(st);
        }

        public unsafe SynopResult<PreemptionPlan> PlanPreemptions(
            ReadOnlySpan<PreemptionCandidate> candidates,
            uint deficitPages,
            uint hostSwapPagesAvail)
        {
            int candCount = candidates.Length;
            SynopServePreemptionCandidateNative[] nativeCands = candCount > 0
                ? new SynopServePreemptionCandidateNative[candCount]
                : Array.Empty<SynopServePreemptionCandidateNative>();
            for (int i = 0; i < candCount; i++)
            {
                nativeCands[i] = candidates[i].ToNative();
            }

            nuint count = 0;
            uint reclaimed = 0;
            fixed (SynopServePreemptionCandidateNative* pCands = nativeCands)
            {
                uint st = NativeMethodsServe.synop_serve_preemption_plan(
                    _handle,
                    candCount > 0 ? pCands : null,
                    (nuint)candCount,
                    deficitPages,
                    hostSwapPagesAvail,
                    null,
                    0,
                    &count,
                    &reclaimed
                );
                if (st != 0u)
                {
                    return SynopResult<PreemptionPlan>.FromLastError(st);
                }

                int actionCount = checked((int)count);
                if (actionCount == 0)
                {
                    return SynopResult<PreemptionPlan>.Ok(
                        new PreemptionPlan(Array.Empty<PreemptionAction>(), reclaimed)
                    );
                }

                SynopServePreemptionActionNative[] nativeActions = new SynopServePreemptionActionNative[actionCount];
                fixed (SynopServePreemptionActionNative* pActions = nativeActions)
                {
                    st = NativeMethodsServe.synop_serve_preemption_plan(
                        _handle,
                        candCount > 0 ? pCands : null,
                        (nuint)candCount,
                        deficitPages,
                        hostSwapPagesAvail,
                        pActions,
                        (nuint)actionCount,
                        &count,
                        &reclaimed
                    );
                    if (st != 0u)
                    {
                        return SynopResult<PreemptionPlan>.FromLastError(st);
                    }
                }

                int actual = checked((int)count);
                if (actual > actionCount)
                {
                    actual = actionCount;
                }
                PreemptionAction[] actions = new PreemptionAction[actual];
                for (int i = 0; i < actual; i++)
                {
                    actions[i] = new PreemptionAction(nativeActions[i]);
                }
                return SynopResult<PreemptionPlan>.Ok(new PreemptionPlan(actions, reclaimed));
            }
        }
    }

    // ============================================================================
    // 5. Lock-Free Telemetry RAII Handles (3 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeHdrHistogramHandle`.</summary>
    public sealed class LockFreeHdrHistogram : IDisposable
    {
        private IntPtr _handle;

        internal LockFreeHdrHistogram(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~LockFreeHdrHistogram()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_hdr_histogram_free(h);
            }
        }

        public static unsafe SynopResult<LockFreeHdrHistogram> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_hdr_histogram_new(&raw);
            return st == 0u
                ? SynopResult<LockFreeHdrHistogram>.Ok(new LockFreeHdrHistogram(raw))
                : SynopResult<LockFreeHdrHistogram>.FromLastError(st);
        }

        public SynopUnitResult RecordUs(ulong latencyUs)
        {
            uint st = NativeMethodsServe.synop_serve_hdr_histogram_record_us(_handle, latencyUs);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<HdrHistogramSummary> Summary()
        {
            ulong count = 0;
            double meanUs = 0.0;
            SynopServeMinMaxUsNative minMax = default;
            uint st = NativeMethodsServe.synop_serve_hdr_histogram_summary(
                _handle, &count, &meanUs, &minMax
            );
            return st == 0u
                ? SynopResult<HdrHistogramSummary>.Ok(
                    new HdrHistogramSummary(count, meanUs, new MinMaxUs(minMax))
                )
                : SynopResult<HdrHistogramSummary>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> PercentileUs(double quantile)
        {
            ulong us = 0;
            uint st = NativeMethodsServe.synop_serve_hdr_histogram_percentile_us(
                _handle, quantile, &us
            );
            return st == 0u
                ? SynopResult<ulong>.Ok(us)
                : SynopResult<ulong>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeTelemetrySidecarHandle`.</summary>
    public sealed class LiveTelemetrySidecar : IDisposable
    {
        private IntPtr _handle;

        internal LiveTelemetrySidecar(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~LiveTelemetrySidecar()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_telemetry_sidecar_free(h);
            }
        }

        public static unsafe SynopResult<LiveTelemetrySidecar> Create(
            ulong seed = 42UL,
            uint samplingRatePpm = 1000000u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_telemetry_sidecar_new(
                seed, samplingRatePpm, &raw
            );
            return st == 0u
                ? SynopResult<LiveTelemetrySidecar>.Ok(new LiveTelemetrySidecar(raw))
                : SynopResult<LiveTelemetrySidecar>.FromLastError(st);
        }

        public SynopUnitResult RecordLatencies(ulong ttftUs, ulong tpotUs, ulong queueWaitUs)
        {
            uint st = NativeMethodsServe.synop_serve_telemetry_sidecar_record_latencies(
                _handle, ttftUs, tpotUs, queueWaitUs
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult RecordCounters(
            uint kvUsed,
            uint kvTotal,
            ulong prefixHit,
            ulong prefixTotal,
            ulong specAccepted,
            ulong specProposed)
        {
            uint st = NativeMethodsServe.synop_serve_telemetry_sidecar_record_counters(
                _handle, kvUsed, kvTotal, prefixHit, prefixTotal, specAccepted, specProposed
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<SloSnapshot> Snapshot()
        {
            SynopServeSloSnapshotNative raw = default;
            uint st = NativeMethodsServe.synop_serve_telemetry_sidecar_snapshot(_handle, &raw);
            return st == 0u
                ? SynopResult<SloSnapshot>.Ok(new SloSnapshot(raw))
                : SynopResult<SloSnapshot>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeTelemetryRingHandle`.</summary>
    public sealed class BoundedTelemetryRing : IDisposable
    {
        private IntPtr _handle;

        internal BoundedTelemetryRing(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~BoundedTelemetryRing()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_telemetry_ring_free(h);
            }
        }

        public static unsafe SynopResult<BoundedTelemetryRing> Create(uint capacityPow2 = 256u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_telemetry_ring_new(capacityPow2, &raw);
            return st == 0u
                ? SynopResult<BoundedTelemetryRing>.Ok(new BoundedTelemetryRing(raw))
                : SynopResult<BoundedTelemetryRing>.FromLastError(st);
        }

        public unsafe SynopResult<bool> TryPush(
            in KvLayerTelemetryRec rec,
            ulong currentIter = 0UL)
        {
            SynopServeKvLayerTelemetryRecNative nativeRec = rec.ToNative();
            byte pushed = 0;
            uint st = NativeMethodsServe.synop_serve_telemetry_ring_try_push(
                _handle, &nativeRec, currentIter, &pushed
            );
            return st == 0u
                ? SynopResult<bool>.Ok(pushed != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<KvLayerTelemetryRec[]> DrainBatch(uint maxBatch)
        {
            int cap = checked((int)maxBatch);
            if (cap == 0)
            {
                nuint zeroCount = 0;
                uint stZero = NativeMethodsServe.synop_serve_telemetry_ring_drain_batch(
                    _handle, 0u, null, 0, &zeroCount
                );
                return stZero == 0u
                    ? SynopResult<KvLayerTelemetryRec[]>.Ok(Array.Empty<KvLayerTelemetryRec>())
                    : SynopResult<KvLayerTelemetryRec[]>.FromLastError(stZero);
            }

            SynopServeKvLayerTelemetryRecNative[] nativeRecs = new SynopServeKvLayerTelemetryRecNative[cap];
            nuint count = 0;
            fixed (SynopServeKvLayerTelemetryRecNative* pRecs = nativeRecs)
            {
                uint st = NativeMethodsServe.synop_serve_telemetry_ring_drain_batch(
                    _handle, maxBatch, pRecs, (nuint)cap, &count
                );
                if (st != 0u)
                {
                    return SynopResult<KvLayerTelemetryRec[]>.FromLastError(st);
                }
            }

            int actual = checked((int)count);
            if (actual > cap)
            {
                actual = cap;
            }
            KvLayerTelemetryRec[] result = new KvLayerTelemetryRec[actual];
            for (int i = 0; i < actual; i++)
            {
                result[i] = KvLayerTelemetryRec.FromNative(nativeRecs[i]);
            }
            return SynopResult<KvLayerTelemetryRec[]>.Ok(result);
        }

        public unsafe SynopResult<TelemetryRingStats> Stats()
        {
            ulong enqueued = 0;
            ulong dropped = 0;
            ulong lastDropIter = 0;
            uint st = NativeMethodsServe.synop_serve_telemetry_ring_stats(
                _handle, &enqueued, &dropped, &lastDropIter
            );
            return st == 0u
                ? SynopResult<TelemetryRingStats>.Ok(
                    new TelemetryRingStats(enqueued, dropped, lastDropIter)
                )
                : SynopResult<TelemetryRingStats>.FromLastError(st);
        }
    }

    // ============================================================================
    // 6. Disaggregated P/D KV Transfer, Frame Transport, RecSys Hook & Frontier Bridge (5 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeInProcessTransferBackendHandle`.</summary>
    public sealed class InProcessKvTransferBackend : IDisposable
    {
        private IntPtr _handle;

        internal InProcessKvTransferBackend(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~InProcessKvTransferBackend()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_inprocess_transfer_backend_free(h);
            }
        }

        public static unsafe SynopResult<InProcessKvTransferBackend> Create(PagedKvPool srcPool)
        {
            if (srcPool == null)
            {
                return SynopResult<InProcessKvTransferBackend>.Err(SynopStatus.ErrNullPointer, "srcPool is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_inprocess_transfer_backend_new(
                srcPool.RawHandle, &raw
            );
            return st == 0u
                ? SynopResult<InProcessKvTransferBackend>.Ok(new InProcessKvTransferBackend(raw))
                : SynopResult<InProcessKvTransferBackend>.FromLastError(st);
        }

        public SynopUnitResult RegisterPeerPool(uint peerId, PagedKvPool peerPool)
        {
            if (peerPool == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "peerPool is null"));
            }
            uint st = NativeMethodsServe.synop_serve_inprocess_transfer_backend_register_peer(
                _handle, peerId, peerPool.RawHandle
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeDisaggPortHandle`.</summary>
    public sealed class DisaggregatedKvTransferPort : IDisposable
    {
        private IntPtr _handle;

        internal DisaggregatedKvTransferPort(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DisaggregatedKvTransferPort()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_disagg_port_free(h);
            }
        }

        public static unsafe SynopResult<DisaggregatedKvTransferPort> Create(
            in DisaggConfig config,
            KvCacheManager kvManager,
            ContinuousBatchScheduler scheduler,
            InProcessKvTransferBackend backend,
            LiveTelemetrySidecar? telemetry = null)
        {
            if (kvManager == null)
            {
                return SynopResult<DisaggregatedKvTransferPort>.Err(SynopStatus.ErrNullPointer, "kvManager is null");
            }
            if (scheduler == null)
            {
                return SynopResult<DisaggregatedKvTransferPort>.Err(SynopStatus.ErrNullPointer, "scheduler is null");
            }
            if (backend == null)
            {
                return SynopResult<DisaggregatedKvTransferPort>.Err(SynopStatus.ErrNullPointer, "backend is null");
            }

            SynopServeDisaggConfigNative nativeCfg = config.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_disagg_port_new(
                &nativeCfg,
                kvManager.RawHandle,
                scheduler.RawHandle,
                backend.RawHandle,
                telemetry != null ? telemetry.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u
                ? SynopResult<DisaggregatedKvTransferPort>.Ok(new DisaggregatedKvTransferPort(raw))
                : SynopResult<DisaggregatedKvTransferPort>.FromLastError(st);
        }

        public unsafe SynopResult<DisaggRole> Role()
        {
            uint tag = 0;
            uint st = NativeMethodsServe.synop_serve_disagg_port_role(_handle, &tag);
            return st == 0u
                ? SynopResult<DisaggRole>.Ok((DisaggRole)tag)
                : SynopResult<DisaggRole>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeFrameTransportHandle`.</summary>
    public sealed class InMemoryFrameTransport : IDisposable
    {
        private IntPtr _handle;

        internal InMemoryFrameTransport(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~InMemoryFrameTransport()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_frame_transport_free(h);
            }
        }

        public static unsafe SynopResult<InMemoryFrameTransport> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_frame_transport_new(&raw);
            return st == 0u
                ? SynopResult<InMemoryFrameTransport>.Ok(new InMemoryFrameTransport(raw))
                : SynopResult<InMemoryFrameTransport>.FromLastError(st);
        }

        public SynopUnitResult InjectTokenFrame(
            ulong reqId,
            uint tokenId,
            uint seqPos,
            float? logprob = null,
            bool isFinal = false)
        {
            uint st = NativeMethodsServe.synop_serve_frame_transport_inject_token(
                _handle,
                reqId,
                tokenId,
                seqPos,
                logprob.HasValue,
                logprob ?? 0.0f,
                isFinal
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public SynopUnitResult PushOutboundTokenFrame(
            ulong reqId,
            uint tokenId,
            uint seqPos,
            float? logprob = null,
            bool isFinal = false)
        {
            uint st = NativeMethodsServe.synop_serve_frame_transport_push_outbound(
                _handle,
                reqId,
                tokenId,
                seqPos,
                logprob.HasValue,
                logprob ?? 0.0f,
                isFinal
            );
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<TokenStreamFrame[]> DrainOutbound(int maxFrames = 64)
        {
            if (maxFrames < 0)
            {
                return SynopResult<TokenStreamFrame[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "maxFrames must be non-negative"
                );
            }
            if (maxFrames == 0)
            {
                nuint zeroCount = 0;
                uint stZero = NativeMethodsServe.synop_serve_frame_transport_drain_outbound(
                    _handle, null, 0, &zeroCount
                );
                return stZero == 0u
                    ? SynopResult<TokenStreamFrame[]>.Ok(Array.Empty<TokenStreamFrame>())
                    : SynopResult<TokenStreamFrame[]>.FromLastError(stZero);
            }

            SynopServeTokenStreamFrameNative[] nativeFrames = new SynopServeTokenStreamFrameNative[maxFrames];
            nuint count = 0;
            fixed (SynopServeTokenStreamFrameNative* pFrames = nativeFrames)
            {
                uint st = NativeMethodsServe.synop_serve_frame_transport_drain_outbound(
                    _handle, pFrames, (nuint)maxFrames, &count
                );
                if (st != 0u)
                {
                    return SynopResult<TokenStreamFrame[]>.FromLastError(st);
                }
            }

            int actual = checked((int)count);
            if (actual > maxFrames)
            {
                actual = maxFrames;
            }
            TokenStreamFrame[] result = new TokenStreamFrame[actual];
            for (int i = 0; i < actual; i++)
            {
                result[i] = new TokenStreamFrame(nativeFrames[i]);
            }
            return SynopResult<TokenStreamFrame[]>.Ok(result);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeRecSysHookHandle`.</summary>
    public sealed class OnlineSubgraphRecSysHook : IDisposable
    {
        private IntPtr _handle;

        internal OnlineSubgraphRecSysHook(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~OnlineSubgraphRecSysHook()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_recsys_hook_free(h);
            }
        }

        public static unsafe SynopResult<OnlineSubgraphRecSysHook> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_recsys_hook_new(&raw);
            return st == 0u
                ? SynopResult<OnlineSubgraphRecSysHook>.Ok(new OnlineSubgraphRecSysHook(raw))
                : SynopResult<OnlineSubgraphRecSysHook>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsCpu()
        {
            byte v = 0;
            uint st = NativeMethodsServe.synop_serve_recsys_hook_is_cpu(_handle, &v);
            return st == 0u
                ? SynopResult<bool>.Ok(v != 0)
                : SynopResult<bool>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeFrontierBridgeHandle`.</summary>
    public sealed class FrontierSpeculativeBridge : IDisposable
    {
        private IntPtr _handle;

        internal FrontierSpeculativeBridge(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~FrontierSpeculativeBridge()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_frontier_bridge_free(h);
            }
        }

        public static unsafe SynopResult<FrontierSpeculativeBridge> CreateMtp(
            uint dModel,
            uint vocabSize,
            uint numDepths = 2u,
            uint verifyLen = 2u,
            ulong seed = 42UL)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_frontier_bridge_new_mtp(
                dModel, vocabSize, numDepths, verifyLen, seed, &raw
            );
            return st == 0u
                ? SynopResult<FrontierSpeculativeBridge>.Ok(new FrontierSpeculativeBridge(raw))
                : SynopResult<FrontierSpeculativeBridge>.FromLastError(st);
        }

        public unsafe SynopResult<string> StrategyDescriptor()
        {
            nuint len = 0;
            uint st = NativeMethodsServe.synop_serve_frontier_bridge_strategy(_handle, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen == 0)
            {
                return SynopResult<string>.Ok(string.Empty);
            }
            byte[] buf = new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                st = NativeMethodsServe.synop_serve_frontier_bridge_strategy(
                    _handle, pBuf, (nuint)buf.Length, &len
                );
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
            }
            int actual = checked((int)len);
            if (actual > byteLen)
            {
                actual = byteLen;
            }
            return SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, 0, actual));
        }
    }

    // ============================================================================
    // 7. Runtime Bundle, Hot-Swap, Multi-LoRA, Speculative, Pipelines & ServingEngine (6 handles)
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeRuntimeBundleHandle`.</summary>
    public sealed class ServingRuntimeBundle : IDisposable
    {
        private IntPtr _handle;

        internal ServingRuntimeBundle(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ServingRuntimeBundle()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_runtime_bundle_free(h);
            }
        }

        public static unsafe SynopResult<ServingRuntimeBundle> FromHfJson(
            string configJson,
            ulong seed = 42UL,
            uint maxResidentAdapters = 64u)
        {
            if (configJson == null)
            {
                return SynopResult<ServingRuntimeBundle>.Err(
                    SynopStatus.ErrNullPointer,
                    "configJson is null"
                );
            }
            byte[] jsonBytes = ServeUtf8Helpers.EncodeNullTerminated(configJson);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pJson = jsonBytes)
            {
                uint st = NativeMethodsServe.synop_serve_runtime_bundle_from_json(
                    pJson, seed, maxResidentAdapters, &raw
                );
                return st == 0u
                    ? SynopResult<ServingRuntimeBundle>.Ok(new ServingRuntimeBundle(raw))
                    : SynopResult<ServingRuntimeBundle>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeWeightHotSwapHandle`.</summary>
    public sealed class WeightHotSwapCoordinator : IDisposable
    {
        private IntPtr _handle;

        internal WeightHotSwapCoordinator(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~WeightHotSwapCoordinator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_weight_hotswap_free(h);
            }
        }

        public static unsafe SynopResult<WeightHotSwapCoordinator> Create(
            ServingRuntimeBundle bundle,
            LiveTelemetrySidecar? telemetry = null)
        {
            if (bundle == null)
            {
                return SynopResult<WeightHotSwapCoordinator>.Err(SynopStatus.ErrNullPointer, "bundle is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_weight_hotswap_new(
                bundle.RawHandle,
                telemetry != null ? telemetry.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u
                ? SynopResult<WeightHotSwapCoordinator>.Ok(new WeightHotSwapCoordinator(raw))
                : SynopResult<WeightHotSwapCoordinator>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> CurrentWeightGen()
        {
            ulong gen = 0;
            uint st = NativeMethodsServe.synop_serve_weight_hotswap_current_gen(_handle, &gen);
            return st == 0u
                ? SynopResult<ulong>.Ok(gen)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<WeightSwapReceipt> PushCutover(
            ServingRuntimeBundle bundle,
            ulong? expectedPrevGen = null)
        {
            if (bundle == null)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrNullPointer, "bundle is null");
            }
            SynopServeWeightSwapReceiptNative raw = default;
            uint st = NativeMethodsServe.synop_serve_weight_hotswap_push_cutover(
                _handle,
                bundle.RawHandle,
                expectedPrevGen.HasValue,
                expectedPrevGen ?? 0UL,
                &raw
            );
            return st == 0u
                ? SynopResult<WeightSwapReceipt>.Ok(new WeightSwapReceipt(raw))
                : SynopResult<WeightSwapReceipt>.FromLastError(st);
        }

        public SynopUnitResult CommitCutover(ulong expectedActiveGen)
        {
            uint st = NativeMethodsServe.synop_serve_weight_hotswap_commit(_handle, expectedActiveGen);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<WeightSwapReceipt> RollbackCutover()
        {
            SynopServeWeightSwapReceiptNative raw = default;
            uint st = NativeMethodsServe.synop_serve_weight_hotswap_rollback(_handle, &raw);
            return st == 0u
                ? SynopResult<WeightSwapReceipt>.Ok(new WeightSwapReceipt(raw))
                : SynopResult<WeightSwapReceipt>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeMultiLoraDispatcherHandle`.</summary>
    public sealed class MultiLoraBatchDispatcher : IDisposable
    {
        private IntPtr _handle;

        internal MultiLoraBatchDispatcher(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MultiLoraBatchDispatcher()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_multi_lora_dispatcher_free(h);
            }
        }

        public static unsafe SynopResult<MultiLoraBatchDispatcher> Create(
            ServingRuntimeBundle bundle,
            uint maxActiveAdaptersPerBatch = 16u,
            LiveTelemetrySidecar? telemetry = null)
        {
            if (bundle == null)
            {
                return SynopResult<MultiLoraBatchDispatcher>.Err(SynopStatus.ErrNullPointer, "bundle is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_multi_lora_dispatcher_new(
                bundle.RawHandle,
                maxActiveAdaptersPerBatch,
                telemetry != null ? telemetry.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u
                ? SynopResult<MultiLoraBatchDispatcher>.Ok(new MultiLoraBatchDispatcher(raw))
                : SynopResult<MultiLoraBatchDispatcher>.FromLastError(st);
        }

        public unsafe SynopResult<uint> AdapterCount()
        {
            uint count = 0;
            uint st = NativeMethodsServe.synop_serve_multi_lora_adapter_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeSpeculativeCoordHandle`.</summary>
    public sealed class SpeculativeDecodeCoordinator : IDisposable
    {
        private IntPtr _handle;

        internal SpeculativeDecodeCoordinator(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SpeculativeDecodeCoordinator()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_speculative_coord_free(h);
            }
        }

        public static unsafe SynopResult<SpeculativeDecodeCoordinator> Create(
            ServingRuntimeBundle bundle,
            KvCacheManager kvManager,
            ushort maxDraftTokens = 4,
            uint maxBatchCandidates = 16u,
            PagedStatePool? statePool = null,
            LiveTelemetrySidecar? telemetry = null)
        {
            if (bundle == null)
            {
                return SynopResult<SpeculativeDecodeCoordinator>.Err(SynopStatus.ErrNullPointer, "bundle is null");
            }
            if (kvManager == null)
            {
                return SynopResult<SpeculativeDecodeCoordinator>.Err(SynopStatus.ErrNullPointer, "kvManager is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_speculative_coord_new(
                bundle.RawHandle,
                kvManager.RawHandle,
                maxDraftTokens,
                maxBatchCandidates,
                statePool != null ? statePool.RawHandle : IntPtr.Zero,
                telemetry != null ? telemetry.RawHandle : IntPtr.Zero,
                &raw
            );
            return st == 0u
                ? SynopResult<SpeculativeDecodeCoordinator>.Ok(new SpeculativeDecodeCoordinator(raw))
                : SynopResult<SpeculativeDecodeCoordinator>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsReady()
        {
            byte ready = 0;
            uint st = NativeMethodsServe.synop_serve_speculative_coord_is_ready(_handle, &ready);
            return st == 0u
                ? SynopResult<bool>.Ok(ready != 0)
                : SynopResult<bool>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServePipelineRegistryHandle`.</summary>
    public sealed class PipelineRegistry : IDisposable
    {
        private IntPtr _handle;

        internal PipelineRegistry(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~PipelineRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_pipeline_registry_free(h);
            }
        }

        public static unsafe SynopResult<PipelineRegistry> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsServe.synop_serve_pipeline_registry_new(&raw);
            return st == 0u
                ? SynopResult<PipelineRegistry>.Ok(new PipelineRegistry(raw))
                : SynopResult<PipelineRegistry>.FromLastError(st);
        }

        public unsafe SynopResult<uint> RouteCount()
        {
            uint count = 0;
            uint st = NativeMethodsServe.synop_serve_pipeline_registry_route_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<PipelineKind?> RouteKind(string route)
        {
            if (route == null)
            {
                return SynopResult<PipelineKind?>.Err(SynopStatus.ErrNullPointer, "route is null");
            }
            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            byte found = 0;
            uint kind = 0;
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_registry_route_kind(
                    _handle, pRoute, &found, &kind
                );
                if (st != 0u)
                {
                    return SynopResult<PipelineKind?>.FromLastError(st);
                }
                return SynopResult<PipelineKind?>.Ok(found != 0 ? (PipelineKind?)(PipelineKind)kind : null);
            }
        }

        public unsafe SynopUnitResult RegisterAutoregressive(
            string route,
            ServingRuntimeBundle bundle,
            in SamplingParams sampling,
            StopCriteriaEvaluator stopEval,
            ulong seed = 42UL)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }
            if (stopEval == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "stopEval is null"));
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            SynopServeSamplingParamsNative nativeSampling = sampling.ToNative();
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_autoregressive(
                    _handle, pRoute, bundle.RawHandle, &nativeSampling, stopEval.RawHandle, seed
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult RegisterEncoder(
            string route,
            ServingRuntimeBundle bundle,
            EncoderPoolingMode pooling = EncoderPoolingMode.MeanPool,
            bool l2Normalize = true)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_encoder(
                    _handle, pRoute, bundle.RawHandle, (uint)pooling, l2Normalize
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult RegisterDenoisingFlow(
            string route,
            ServingRuntimeBundle bundle,
            long dim0,
            long dim1,
            long dim2,
            uint timeEmbedDim = 16u,
            float shift = 1.0f)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_denoising_flow(
                    _handle, pRoute, bundle.RawHandle, dim0, dim1, dim2, timeEmbedDim, shift
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult RegisterDiscreteDiffusion(
            string route,
            ServingRuntimeBundle bundle,
            uint vocabSize,
            uint dModel,
            uint genLen = 8u,
            uint tidarBlockLen = 0u,
            ulong seed = 42UL)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_discrete_diffusion(
                    _handle, pRoute, bundle.RawHandle, vocabSize, dModel, genLen, tidarBlockLen, seed
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult RegisterWorldRollout(
            string route,
            ServingRuntimeBundle bundle)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            fixed (byte* pRoute = routeBytes)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_world_rollout(
                    _handle, pRoute, bundle.RawHandle
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult RegisterRealtimeControl(
            string route,
            ServingRuntimeBundle bundle,
            ReadOnlySpan<float> lower,
            ReadOnlySpan<float> upper,
            float defaultHz = 50.0f,
            uint historyWindow = 4u)
        {
            if (route == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "route is null"));
            }
            if (bundle == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "bundle is null"));
            }
            if (lower.Length != upper.Length)
            {
                return SynopUnitResult.Err(
                    new SynopError(SynopStatus.ErrInvalidArg, "lower and upper action bounds must have equal length")
                );
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            fixed (byte* pRoute = routeBytes)
            fixed (float* pLower = lower)
            fixed (float* pUpper = upper)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_register_realtime_control(
                    _handle,
                    pRoute,
                    bundle.RawHandle,
                    pLower,
                    pUpper,
                    (nuint)lower.Length,
                    defaultHz,
                    historyWindow
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<PipelineExecutionResult> ExecuteTensor(
            string route,
            Tensor inputTensor,
            ulong reqId = 1UL,
            uint maxSteps = 2u,
            int maxOutputTokens = 64)
        {
            if (route == null)
            {
                return SynopResult<PipelineExecutionResult>.Err(SynopStatus.ErrNullPointer, "route is null");
            }
            if (inputTensor == null)
            {
                return SynopResult<PipelineExecutionResult>.Err(SynopStatus.ErrNullPointer, "inputTensor is null");
            }
            if (maxOutputTokens < 0)
            {
                return SynopResult<PipelineExecutionResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "maxOutputTokens must be non-negative"
                );
            }

            byte[] routeBytes = ServeUtf8Helpers.EncodeNullTerminated(route);
            uint[] tokenBuf = maxOutputTokens > 0 ? new uint[maxOutputTokens] : Array.Empty<uint>();
            SynopServeResponseInfoNative rawInfo = default;

            fixed (byte* pRoute = routeBytes)
            fixed (uint* pTokens = tokenBuf)
            {
                uint st = NativeMethodsServe.synop_serve_pipeline_execute_tensor(
                    _handle,
                    pRoute,
                    inputTensor.RawHandle,
                    reqId,
                    maxSteps,
                    &rawInfo,
                    maxOutputTokens > 0 ? pTokens : null,
                    (nuint)maxOutputTokens
                );
                if (st != 0u)
                {
                    return SynopResult<PipelineExecutionResult>.FromLastError(st);
                }
            }

            ServeResponseInfo info = new ServeResponseInfo(rawInfo);
            int actualCount = checked((int)info.GeneratedTokenCount);
            if (actualCount > maxOutputTokens)
            {
                actualCount = maxOutputTokens;
            }
            uint[] tokens = actualCount > 0 ? new uint[actualCount] : Array.Empty<uint>();
            if (actualCount > 0)
            {
                Array.Copy(tokenBuf, tokens, actualCount);
            }
            return SynopResult<PipelineExecutionResult>.Ok(new PipelineExecutionResult(info, tokens));
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopServeEngineHandle`.</summary>
    public sealed class ServingEngine : IDisposable
    {
        private IntPtr _handle;

        internal ServingEngine(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ServingEngine()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsServe.synop_serve_engine_free(h);
            }
        }

        public static unsafe SynopResult<ServingEngine> Create(
            string modelId,
            ServingRuntimeBundle bundle,
            KvCacheManager kvManager,
            PrefixRadixCache prefixCache,
            LiveTelemetrySidecar telemetry,
            AdmissionGovernanceController governance,
            uint maxQueueDepth = 256u)
        {
            if (modelId == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "modelId is null");
            }
            if (bundle == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "bundle is null");
            }
            if (kvManager == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "kvManager is null");
            }
            if (prefixCache == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "prefixCache is null");
            }
            if (telemetry == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "telemetry is null");
            }
            if (governance == null)
            {
                return SynopResult<ServingEngine>.Err(SynopStatus.ErrNullPointer, "governance is null");
            }

            byte[] idBytes = ServeUtf8Helpers.EncodeNullTerminated(modelId);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pId = idBytes)
            {
                uint st = NativeMethodsServe.synop_serve_engine_new(
                    pId,
                    bundle.RawHandle,
                    kvManager.RawHandle,
                    prefixCache.RawHandle,
                    telemetry.RawHandle,
                    governance.RawHandle,
                    maxQueueDepth,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ServingEngine>.Ok(new ServingEngine(raw))
                    : SynopResult<ServingEngine>.FromLastError(st);
            }
        }

        public unsafe SynopResult<string> ModelId()
        {
            nuint len = 0;
            uint st = NativeMethodsServe.synop_serve_engine_model_id(_handle, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen == 0)
            {
                return SynopResult<string>.Ok(string.Empty);
            }
            byte[] buf = new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                st = NativeMethodsServe.synop_serve_engine_model_id(
                    _handle, pBuf, (nuint)buf.Length, &len
                );
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
            }
            int actual = checked((int)len);
            if (actual > byteLen)
            {
                actual = byteLen;
            }
            return SynopResult<string>.Ok(Encoding.UTF8.GetString(buf, 0, actual));
        }

        public unsafe SynopResult<ulong> ActiveWeightGeneration()
        {
            ulong gen = 0;
            uint st = NativeMethodsServe.synop_serve_engine_active_weight_gen(_handle, &gen);
            return st == 0u
                ? SynopResult<ulong>.Ok(gen)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<SloSnapshot> SloSnapshot()
        {
            SynopServeSloSnapshotNative raw = default;
            uint st = NativeMethodsServe.synop_serve_engine_slo_snapshot(_handle, &raw);
            return st == 0u
                ? SynopResult<SloSnapshot>.Ok(new SloSnapshot(raw))
                : SynopResult<SloSnapshot>.FromLastError(st);
        }

        public unsafe SynopResult<bool> GracefulDrain(ulong timeoutMs = 500UL)
        {
            byte drained = 0;
            uint st = NativeMethodsServe.synop_serve_engine_graceful_drain(
                _handle, timeoutMs, &drained
            );
            return st == 0u
                ? SynopResult<bool>.Ok(drained != 0)
                : SynopResult<bool>.FromLastError(st);
        }
    }
}
