package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeServe;
import rs.synop.serve.ContinuousBatchScheduler;
import rs.synop.serve.DecodeBucketRunner;
import rs.synop.serve.DisaggConfig;
import rs.synop.serve.DisaggPort;
import rs.synop.serve.FrameTransport;
import rs.synop.serve.FrontierBridge;
import rs.synop.serve.GrammarFSM;
import rs.synop.serve.HdrHistogram;
import rs.synop.serve.InProcessTransferBackend;
import rs.synop.serve.KvCacheManager;
import rs.synop.serve.KvLayerTelemetryRec;
import rs.synop.serve.KvQuantDesc;
import rs.synop.serve.LogitProcessorChain;
import rs.synop.serve.MultiLoraDispatcher;
import rs.synop.serve.OffloadPrefetcher;
import rs.synop.serve.OnlineStateTable;
import rs.synop.serve.PagedKvPool;
import rs.synop.serve.PagedStatePool;
import rs.synop.serve.PipelineRegistry;
import rs.synop.serve.PreemptionCoordinator;
import rs.synop.serve.PrefixRadixCache;
import rs.synop.serve.RecSysHook;
import rs.synop.serve.RecurrentKvCacheMode;
import rs.synop.serve.RuntimeBundle;
import rs.synop.serve.SamplingParams;
import rs.synop.serve.Serve;
import rs.synop.serve.ServeCatalog;
import rs.synop.serve.ServeOutputs.CalibrationMetrics;
import rs.synop.serve.ServeOutputs.CoalescedPageRun;
import rs.synop.serve.ServeOutputs.DecisionScoreResult;
import rs.synop.serve.ServeOutputs.DecodeBucketSelection;
import rs.synop.serve.ServeOutputs.DecodeBucketStats;
import rs.synop.serve.ServeOutputs.EscalationResult;
import rs.synop.serve.ServeOutputs.HdrHistogramSummary;
import rs.synop.serve.ServeOutputs.KvCacheManagerStats;
import rs.synop.serve.ServeOutputs.KvPageTensors;
import rs.synop.serve.ServeOutputs.KvQuantDescInfo;
import rs.synop.serve.ServeOutputs.KvRewindInfo;
import rs.synop.serve.ServeOutputs.OffloadPrefetchStats;
import rs.synop.serve.ServeOutputs.PagedKvPoolStats;
import rs.synop.serve.ServeOutputs.PipelineExecuteResult;
import rs.synop.serve.ServeOutputs.PreemptionCandidate;
import rs.synop.serve.ServeOutputs.PreemptionPlanResult;
import rs.synop.serve.ServeOutputs.PrefixCacheMetrics;
import rs.synop.serve.ServeOutputs.PrefixMatchInfo;
import rs.synop.serve.ServeOutputs.RouteKindResult;
import rs.synop.serve.ServeOutputs.SampledTokenInfo;
import rs.synop.serve.ServeOutputs.StateSlotHandle;
import rs.synop.serve.ServeOutputs.StepPlanInfo;
import rs.synop.serve.ServeOutputs.SubmittedIds;
import rs.synop.serve.ServeOutputs.TelemetryRingStats;
import rs.synop.serve.ServeOutputs.TokenStreamFrame;
import rs.synop.serve.ServeOutputs.WeightSwapReceipt;
import rs.synop.serve.ServingEngine;
import rs.synop.serve.ServingGovernance;
import rs.synop.serve.SloSnapshot;
import rs.synop.serve.SpeculativeCoordinator;
import rs.synop.serve.StatelessTokenSampler;
import rs.synop.serve.StopCriteria;
import rs.synop.serve.StreamingDetokenizer;
import rs.synop.serve.TelemetryRing;
import rs.synop.serve.TelemetrySidecar;
import rs.synop.serve.TokenBudgetPlanner;
import rs.synop.serve.WeightHotSwap;

final class Stage4ServeTest {

    private static final String TINY_LLAMA_JSON =
            "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,"
                    + "\"intermediate_size\":32,\"num_hidden_layers\":1,"
                    + "\"num_attention_heads\":2,\"num_key_value_heads\":2,"
                    + "\"max_position_embeddings\":32}";

    // =========================================================================
    // 1. POD Struct Layout Verification (23/23 exact C99 SYNOP_STATIC_ASSERT match)
    // =========================================================================

    @Test
    void allTwentyThreePodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(48L, NativeServe.SAMPLING_PARAMS_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.SAMPLED_TOKEN_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.KV_QUANT_DESC_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.PREFIX_MATCH_INFO_LAYOUT.byteSize());
        assertEquals(56L, NativeServe.PREFIX_CACHE_METRICS_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.KV_REWIND_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeServe.TOKEN_BUDGET_PLANNER_LAYOUT.byteSize());
        assertEquals(16L, NativeServe.SUBMITTED_IDS_LAYOUT.byteSize());
        assertEquals(16L, NativeServe.STEP_PLAN_INFO_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.DECODE_BUCKET_STATS_LAYOUT.byteSize());
        assertEquals(48L, NativeServe.OFFLOAD_PREFETCH_STATS_LAYOUT.byteSize());
        assertEquals(16L, NativeServe.STATE_SLOT_HANDLE_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.PREEMPTION_CANDIDATE_LAYOUT.byteSize());
        assertEquals(16L, NativeServe.PREEMPTION_ACTION_LAYOUT.byteSize());
        assertEquals(16L, NativeServe.MIN_MAX_US_LAYOUT.byteSize());
        assertEquals(80L, NativeServe.SLO_SNAPSHOT_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.KV_LAYER_TELEMETRY_REC_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.DISAGG_CONFIG_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.COALESCED_PAGE_RUN_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.WEIGHT_SWAP_RECEIPT_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.TOKEN_STREAM_FRAME_LAYOUT.byteSize());
        assertEquals(24L, NativeServe.RESPONSE_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeServe.CATALOG_INFO_LAYOUT.byteSize());
        assertEquals(56L, NativeServe.CALIBRATION_METRICS_LAYOUT.byteSize());
        assertEquals(48L, NativeServe.DECISION_SUMMARY_LAYOUT.byteSize());
        assertEquals(32L, NativeServe.ESCALATION_RESULT_LAYOUT.byteSize());
    }

    // =========================================================================
    // 2. Catalog & Clock
    // =========================================================================

    @Test
    void serveCatalogAndMonotonicClockWorkLive() {
        ServeCatalog cat = Serve.catalog().unwrap();
        assertEquals(122, cat.pubUseSymbolCount());
        assertTrue(cat.pipelineKindCount() >= 6);
        assertTrue(cat.stopReasonCount() >= 7);
        assertTrue(cat.disaggRoleCount() >= 3);
        assertTrue(cat.preemptionPolicyCount() >= 3);
        assertTrue(cat.msa2OffloadBlockTokens() > 0);
        assertTrue(cat.msa2OffloadHeadDim() > 0);
        assertTrue(cat.msa2OffloadPageBytes() > 0);

        long t0 = Serve.monotonicNowNs();
        long t1 = Serve.monotonicNowNs();
        assertTrue(t0 > 0L);
        assertTrue(t1 >= t0);
    }

    // =========================================================================
    // 3. Sampling, GrammarFSM, LogitProcessorChain, StopCriteria, Detokenizer
    // =========================================================================

    @Test
    void samplerGrammarLogitChainStopCriteriaAndDetokenizerWorkLive() {
        SamplingParams greedy = SamplingParams.greedy(8).unwrap();
        assertTrue(greedy.validate().unwrap());
        assertEquals(8, greedy.maxNewTokens());

        SamplingParams stoch = SamplingParams.stochastic(
                123L, 0.8f, 4, 0.9f, 16, 0.05f, 1.1f).unwrap();
        assertFalse(stoch.validate().unwrap());

        // StopCriteria
        try (StopCriteria stop = StopCriteria.create(new int[] {2}, 4, 1).unwrap()) {
            assertTrue(stop.isValid());
            stop.addSequence(new int[] {5, 6}).unwrap();
            assertEquals(
                    NativeServe.SYNOP_SERVE_STOP_EOS_TOKEN,
                    stop.evaluate(new int[] {1}, 2, 2, false).unwrap());
            assertEquals(
                    NativeServe.SYNOP_SERVE_STOP_SEQUENCE_MATCHED,
                    stop.evaluate(new int[] {5}, 6, 2, false).unwrap());
            assertEquals(
                    NativeServe.SYNOP_SERVE_STOP_MAX_NEW_TOKENS,
                    stop.evaluate(new int[] {1, 3, 4}, 7, 4, false).unwrap());
            assertEquals(
                    NativeServe.SYNOP_SERVE_STOP_NOT_STOPPED,
                    stop.evaluate(new int[] {1}, 3, 2, false).unwrap());
        }

        // GrammarFSM
        try (GrammarFSM grammar = GrammarFSM.fromAllowed(6, new int[] {1, 3}).unwrap()) {
            assertTrue(grammar.isValid());
            float[] masked = new float[] {5.0f, 1.0f, 10.0f, 2.0f, 8.0f, 9.0f};
            int allowedCount = grammar.applyMask(1L, 0, masked).unwrap();
            assertEquals(2, allowedCount);
            assertTrue(Float.isInfinite(masked[0]) && masked[0] < 0f);
            assertEquals(1.0f, masked[1], 1e-6f);
            assertTrue(Float.isInfinite(masked[2]) && masked[2] < 0f);
            assertEquals(2.0f, masked[3], 1e-6f);

            // StatelessTokenSampler (greedy & grammar-constrained)
            try (StatelessTokenSampler sampler = StatelessTokenSampler.create(42L).unwrap()) {
                assertTrue(sampler.isValid());
                float[] logits = new float[] {-1.0f, 0.5f, 3.2f, 1.0f, 0.1f, 0.2f};
                SampledTokenInfo tok = sampler.step(logits, greedy).unwrap();
                assertEquals(2, tok.tokenId());
                assertEquals(1, tok.generatedLen());

                SampledTokenInfo constrained = sampler.step(
                        logits, greedy, 7L, 0L, 0, 0.0f, new int[] {0}, new int[] {99},
                        grammar, 0).unwrap();
                assertEquals(3, constrained.tokenId());

                SampledTokenInfo sampledStoch = sampler.step(
                        logits, stoch, 7L, 1L, 1, (float) constrained.cumulativeLogprob(),
                        new int[] {0, 3}, new int[] {99}, null, 0).unwrap();
                assertTrue(sampledStoch.tokenId() >= 0 && sampledStoch.tokenId() < logits.length);
            }

            // LogitProcessorChain + standalone no-repeat n-gram
            try (LogitProcessorChain chain = LogitProcessorChain.create().unwrap()) {
                assertTrue(chain.isValid());
                chain.addNoRepeatNgram(2).unwrap();
                chain.addTypicalWarper(0.95f, 1).unwrap();
                chain.addEtaWarper(0.01f, 1).unwrap();
                chain.addEpsilonWarper(0.01f, 1).unwrap();
                assertEquals(4L, chain.stageCount().unwrap());

                float[] chainLogits = new float[] {1.0f, 2.0f, 3.0f, 4.0f, 0.5f, 0.1f};
                float[] out = chain.process(
                        1L, new int[] {1, 2, 1}, stoch, grammar, 0, chainLogits).unwrap();
                assertEquals(6, out.length);
            }
        }

        float[] ngramLogits = new float[] {1.0f, 2.0f, 3.0f, 4.0f};
        Serve.applyNoRepeatNgram(ngramLogits, new int[] {1, 2, 1}, 2).unwrap();
        assertTrue(Float.isInfinite(ngramLogits[2]) && ngramLogits[2] < 0f);

        // StreamingDetokenizer
        try (StreamingDetokenizer detok = StreamingDetokenizer.create(
                new String[] {"<bos>", "Hello", " world", "<eos>"},
                new int[] {0, 3}).unwrap()) {
            assertTrue(detok.isValid());
            assertEquals("", detok.pushToken(0).unwrap());
            assertEquals("Hello", detok.pushToken(1).unwrap());
            assertEquals(" world", detok.pushToken(2).unwrap());
            assertEquals("", detok.flush().unwrap());
        }
    }

    // =========================================================================
    // 4. PagedKvPool, PrefixRadixCache, KvCacheManager
    // =========================================================================

    @Test
    void pagedKvPoolPrefixRadixCacheAndKvCacheManagerWorkLive() {
        try (KvQuantDesc qd = KvQuantDesc.denseF32(4, 2, 8, 1).unwrap();
             PagedKvPool pool = PagedKvPool.create(qd, 16).unwrap();
             PrefixRadixCache radix = PrefixRadixCache.create(pool, qd, 8).unwrap();
             KvCacheManager kvMgr = KvCacheManager.create(pool, qd).unwrap()) {

            KvQuantDescInfo qInfo = qd.info().unwrap();
            assertEquals(4, qInfo.pageSizeTokens());
            assertEquals(2, qInfo.numKvHeads());
            assertEquals(8, qInfo.headDim());
            assertTrue(qInfo.blockBytes() > 0L);

            PagedKvPoolStats pStats = pool.stats().unwrap();
            assertEquals(16, pStats.totalBlocks());
            assertEquals(16, pStats.freeBlocks());

            // 4-tuple isolated PrefixRadixCache
            int[] prompt = new int[] {10, 11, 12, 13, 14, 15, 16, 17};
            long inserted = radix.insertPages(prompt, 0L, null).unwrap();
            assertEquals(2L, inserted);

            PrefixMatchInfo hit = radix.match(prompt, 0L, null).unwrap();
            assertEquals(2, hit.matchedPages());
            assertEquals(8, hit.matchedTokens());
            assertEquals(8L, hit.recomputeSavedTokens());

            // Different adapter slot must NOT hit
            PrefixMatchInfo isolatedMiss = radix.match(prompt, 99L, null).unwrap();
            assertEquals(0, isolatedMiss.matchedPages());

            PrefixCacheMetrics metrics = radix.metrics().unwrap();
            assertTrue(metrics.lookupTotal() >= 2L);
            assertTrue(metrics.hitTokensTotal() >= 8L);

            // KvCacheManager allocate / write / read / rewind / free
            kvMgr.allocateSequence(101L, 1001L, 2).unwrap();
            kvMgr.setTokenLen(1001L, 8).unwrap();
            KvCacheManagerStats mgrStats = kvMgr.stats().unwrap();
            assertTrue(mgrStats.usedBlocks() >= 2);

            float[] pageData = new float[2 * 4 * 8];
            for (int i = 0; i < pageData.length; i++) {
                pageData[i] = i * 0.25f;
            }
            try (Tensor kPage = Tensor.fromF32(pageData, new long[] {2L, 4L, 8L}).unwrap();
                 Tensor vPage = Tensor.fromF32(pageData, new long[] {2L, 4L, 8L}).unwrap()) {
                int blockId = kvMgr.writePageTensors(1001L, 0, kPage, vPage).unwrap();
                assertTrue(blockId >= 0);

                try (KvPageTensors readBack = kvMgr.readPageTensors(1001L, 0).unwrap()) {
                    assertTrue(readBack.found());
                    assertNotNull(readBack.kPage());
                    assertNotNull(readBack.vPage());
                    assertArrayEquals(pageData, readBack.kPage().toF32Array().unwrap(), 1e-5f);
                }
            }

            KvRewindInfo rew = kvMgr.rewindSequence(1001L, 3).unwrap();
            assertEquals(1001L, rew.seqIdRaw());
            assertEquals(8, rew.previousTokenLen());
            assertEquals(3, rew.committedTokenLen());

            int freed = kvMgr.freeSequence(1001L).unwrap();
            assertTrue(freed >= 1);
        }
    }

    // =========================================================================
    // 5. ContinuousBatchScheduler, DecodeBucketRunner, Governance, Offload, StatePool, Preemption
    // =========================================================================

    @Test
    void schedulerBucketsGovernanceOffloadStateAndPreemptionWorkLive() {
        TokenBudgetPlanner planner = TokenBudgetPlanner.createDefault().unwrap();
        assertTrue(planner.stepTokenBudget() > 0);
        assertTrue(planner.kvPageSize() > 0);

        // ContinuousBatchScheduler
        try (ContinuousBatchScheduler sched =
                     ContinuousBatchScheduler.create(planner, 32, 8).unwrap()) {
            assertTrue(sched.isValid());
            SubmittedIds ids = sched.submitRequest(
                    new int[] {1, 2, 3, 4}, 8, 1, (byte) 0).unwrap();
            assertTrue(ids.reqId() > 0L);
            assertTrue(ids.seqId() > 0L);

            StepPlanInfo plan = sched.planNextStep(64, 16, 16).unwrap();
            assertFalse(plan.isEmpty());
            assertEquals(1, plan.activeSeqCount());
            assertEquals(1, sched.activeSequenceCount().unwrap());

            sched.commitStepProgress(ids.seqId(), 4, 1, 1, true).unwrap();
            assertEquals(0, sched.activeSequenceCount().unwrap());
        }

        // DecodeBucketRunner
        try (DecodeBucketRunner runner = DecodeBucketRunner.create(new int[] {1, 4, 8, 16}).unwrap()) {
            DecodeBucketSelection sel = runner.select(3).unwrap();
            assertTrue(sel.found());
            assertEquals(4, sel.bucketSize());
            runner.markCaptured(4).unwrap();

            List<DecodeBucketStats> stats = runner.snapshotStats().unwrap();
            assertEquals(4, stats.size());
            assertTrue(stats.stream().anyMatch(s -> s.bucketSize() == 4 && s.captured()));
        }

        // ServingGovernance
        try (ServingGovernance gov = ServingGovernance.create(16, 32, 0.95f).unwrap()) {
            gov.setTenantPolicy(42L, 4, (short) 10, (byte) 1).unwrap();
            int maxInFlight = gov.checkAndReserve(42L, 2, 0.25f, 0).unwrap();
            assertEquals(4, maxInFlight);
            long score = gov.fairnessScore(42L, 500L).unwrap();
            assertTrue(score >= 0L);
            gov.release(42L, 2, 16L).unwrap();
        }

        // OffloadPrefetcher
        try (OffloadPrefetcher prefetcher = OffloadPrefetcher.create(4, 8, 4).unwrap()) {
            float[] blk = new float[4 * 8];
            for (int i = 0; i < blk.length; i++) {
                blk[i] = i + 1f;
            }
            int bytes = prefetcher.offloadBlock((short) 0, 1, blk).unwrap();
            assertTrue(bytes > 0);
            int prefetched = prefetcher.scheduleLookahead((short) 0, new int[] {1}).unwrap();
            assertTrue(prefetched >= 0);
            OffloadPrefetchStats oStats = prefetcher.stats().unwrap();
            assertEquals(1, oStats.storedHostPages());
            assertTrue(oStats.totalHostBytes() > 0L);
        }

        // PagedStatePool & OnlineStateTable
        try (PagedStatePool statePool = PagedStatePool.create(8).unwrap();
             OnlineStateTable stateTable = OnlineStateTable.create(statePool).unwrap();
             Tensor ssmState = Tensor.zerosF32(new long[] {2L, 4L}).unwrap()) {
            assertEquals(8, statePool.available().unwrap());
            StateSlotHandle slot = statePool.allocSsm(501L, ssmState, 0L).unwrap();
            assertEquals(501L, slot.seqIdRaw());
            assertEquals(7, statePool.available().unwrap());
            long snapId = statePool.cowSnapshot(slot, (byte) 1).unwrap();
            assertTrue(snapId >= 0L);
            statePool.freeSlot(slot).unwrap();
            assertEquals(8, statePool.available().unwrap());

            stateTable.register(601L, 602L, ssmState, 0L).unwrap();
            stateTable.remove(602L).unwrap();
        }

        // PreemptionCoordinator
        try (PreemptionCoordinator coord = PreemptionCoordinator.create(
                NativeServe.SYNOP_SERVE_PREEMPT_ADAPTIVE, 64, 4).unwrap()) {
            List<PreemptionCandidate> cands = List.of(
                    new PreemptionCandidate(10L, 100L, 16, 4, 1, false),
                    new PreemptionCandidate(11L, 200L, 128, 6, 0, false));
            PreemptionPlanResult res = coord.plan(cands, 4, 8).unwrap();
            assertFalse(res.actions().isEmpty());
            assertTrue(res.reclaimedPages() >= 4);
        }
    }

    // =========================================================================
    // 6. Lock-Free Telemetry (HdrHistogram, TelemetrySidecar, TelemetryRing)
    // =========================================================================

    @Test
    void hdrHistogramTelemetrySidecarAndTelemetryRingWorkLive() {
        try (HdrHistogram hist = HdrHistogram.create().unwrap()) {
            hist.recordUs(100L).unwrap();
            hist.recordUs(200L).unwrap();
            hist.recordUs(300L).unwrap();
            HdrHistogramSummary sum = hist.summary().unwrap();
            assertEquals(3L, sum.count());
            assertEquals(100L, sum.minMaxUs().minUs());
            assertEquals(300L, sum.minMaxUs().maxUs());
            assertTrue(sum.meanUs() >= 190.0 && sum.meanUs() <= 210.0);
            long p50 = hist.percentileUs(0.50).unwrap();
            assertTrue(p50 >= 100L && p50 <= 300L);
        }

        try (TelemetrySidecar sidecar = TelemetrySidecar.create(42L, 1_000_000).unwrap()) {
            sidecar.recordLatencies(1500L, 250L, 100L).unwrap();
            sidecar.recordCounters(4, 16, 8L, 10L, 3L, 4L).unwrap();
            SloSnapshot slo = sidecar.snapshot().unwrap();
            assertEquals(4, slo.kvUsedPages());
            assertEquals(16, slo.kvTotalPages());
            assertEquals(3L, slo.specAcceptedTokens());
            assertEquals(0.25, slo.kvUtilizationRatio(), 1e-5);
            assertEquals(0.8, slo.prefixHitRate(), 1e-5);
        }

        try (TelemetryRing ring = TelemetryRing.create(64).unwrap()) {
            KvLayerTelemetryRec r1 = new KvLayerTelemetryRec(
                    77L, Serve.monotonicNowNs(), 120.5f, 0.9f, 4.2f, (short) 0, (byte) 1, (byte) 0);
            KvLayerTelemetryRec r2 = new KvLayerTelemetryRec(
                    78L, Serve.monotonicNowNs(), 130.0f, 0.95f, 3.8f, (short) 1, (byte) 1, (byte) 0);
            assertTrue(ring.tryPush(r1, 1L).unwrap());
            assertTrue(ring.tryPush(r2, 2L).unwrap());

            List<KvLayerTelemetryRec> drained = ring.drainBatch(8).unwrap();
            assertEquals(2, drained.size());
            assertEquals(77L, drained.get(0).reqIdRaw());
            assertEquals(78L, drained.get(1).reqIdRaw());

            TelemetryRingStats stats = ring.stats().unwrap();
            assertEquals(2L, stats.enqueued());
            assertEquals(0L, stats.dropped());
        }
    }

    // =========================================================================
    // 7. Disaggregated P/D Transfer, FrameTransport, RecSysHook, FrontierBridge
    // =========================================================================

    @Test
    void disaggConfigPortFrameTransportRecSysAndFrontierBridgeWorkLive() {
        DisaggConfig cfg = DisaggConfig.createDefault(
                NativeServe.SYNOP_SERVE_DISAGG_PREFILL, 1, true).unwrap();
        assertEquals(NativeServe.SYNOP_SERVE_DISAGG_PREFILL, cfg.role());
        assertEquals(1, cfg.localPeerId());
        assertTrue(cfg.enableLayerwisePipeline());

        List<CoalescedPageRun> runs = Serve.disaggCoalescePageRuns(
                new int[] {0, 1, 2, 10, 11},
                new int[] {4, 5, 6, 20, 21},
                4096L).unwrap();
        assertEquals(2, runs.size());
        assertEquals(3, runs.get(0).pageCount());
        assertEquals(2, runs.get(1).pageCount());

        try (KvQuantDesc qd = KvQuantDesc.denseF32(4, 2, 8, 1).unwrap();
             PagedKvPool srcPool = PagedKvPool.create(qd, 8).unwrap();
             PagedKvPool peerPool = PagedKvPool.create(qd, 8).unwrap();
             KvCacheManager kvMgr = KvCacheManager.create(srcPool, qd).unwrap();
             ContinuousBatchScheduler sched = ContinuousBatchScheduler.create().unwrap();
             InProcessTransferBackend backend = InProcessTransferBackend.create(srcPool).unwrap();
             TelemetrySidecar tele = TelemetrySidecar.create(7L, 1_000_000).unwrap()) {
            backend.registerPeer(2, peerPool).unwrap();
            try (DisaggPort port = DisaggPort.create(cfg, kvMgr, sched, backend, tele).unwrap()) {
                assertTrue(port.isValid());
                assertEquals(NativeServe.SYNOP_SERVE_DISAGG_PREFILL, port.role().unwrap());
            }
        }

        try (FrameTransport transport = FrameTransport.create().unwrap()) {
            transport.injectToken(11L, 5, 0, true, -0.2f, false).unwrap();
            transport.pushOutbound(11L, 6, 1, true, -0.3f, true).unwrap();
            List<TokenStreamFrame> frames = transport.drainOutbound().unwrap();
            assertEquals(1, frames.size());
            assertEquals(11L, frames.get(0).reqIdRaw());
            assertEquals(6, frames.get(0).tokenId());
            assertTrue(frames.get(0).hasLogprob());
            assertEquals(-0.3f, frames.get(0).logprob(), 1e-5f);
        }

        try (RecSysHook hook = RecSysHook.create().unwrap()) {
            assertTrue(hook.isValid());
            assertTrue(hook.isCpu().unwrap());
        }

        try (FrontierBridge bridge = FrontierBridge.newMtp(16, 32, 2, 4, 99L).unwrap()) {
            assertTrue(bridge.isValid());
            String strat = bridge.strategy().unwrap();
            assertNotNull(strat);
            assertFalse(strat.isEmpty());
        }
    }

    // =========================================================================
    // 8. RuntimeBundle, WeightHotSwap, MultiLora, Speculative, PipelineRegistry, ServingEngine
    // =========================================================================

    @Test
    void runtimeBundleHotSwapMultiLoraSpeculativePipelinesAndServingEngineWorkLive() {
        try (RuntimeBundle bundle = RuntimeBundle.fromJson(TINY_LLAMA_JSON, 42L, 4).unwrap();
             TelemetrySidecar tele = TelemetrySidecar.create(42L, 1_000_000).unwrap();
             KvQuantDesc qd = KvQuantDesc.denseF32(4, 2, 8, 1).unwrap();
             PagedKvPool pool = PagedKvPool.create(qd, 16).unwrap();
             KvCacheManager kvMgr = KvCacheManager.create(pool, qd).unwrap();
             PrefixRadixCache radix = PrefixRadixCache.create(pool, qd, 8).unwrap();
             PagedStatePool statePool = PagedStatePool.create(8).unwrap();
             ServingGovernance gov = ServingGovernance.create(16, 32, 0.95f).unwrap()) {

            assertTrue(bundle.isValid());

            // WeightHotSwap (pushCutover -> rollback -> pushCutover -> commit)
            try (WeightHotSwap hotswap = WeightHotSwap.create(bundle, tele).unwrap()) {
                long gen0 = hotswap.currentGen().unwrap();
                WeightSwapReceipt r1 = hotswap.pushCutover(bundle, true, gen0).unwrap();
                assertEquals(gen0, r1.previousGen());
                assertTrue(r1.activeGen() > gen0);

                WeightSwapReceipt rolled = hotswap.rollback().unwrap();
                assertEquals(r1.activeGen(), rolled.previousGen());
                assertTrue(rolled.activeGen() > r1.activeGen());

                WeightSwapReceipt r2 = hotswap.pushCutover(bundle, false, 0L).unwrap();
                hotswap.commit(r2.activeGen()).unwrap();
                assertEquals(r2.activeGen(), hotswap.currentGen().unwrap());
            }

            // MultiLoraDispatcher
            try (MultiLoraDispatcher lora = MultiLoraDispatcher.create(bundle, 4, tele).unwrap()) {
                assertTrue(lora.isValid());
                assertEquals(0, lora.adapterCount().unwrap());
            }

            // SpeculativeCoordinator
            try (SpeculativeCoordinator spec = SpeculativeCoordinator.create(
                    bundle, kvMgr, (short) 4, 8, statePool, tele).unwrap()) {
                assertTrue(spec.isValid());
                assertTrue(spec.isReady().unwrap());
            }

            // PipelineRegistry (all 6 pipeline kinds + executeTensor)
            SamplingParams greedy = SamplingParams.greedy(4).unwrap();
            try (StopCriteria stop = StopCriteria.create(new int[] {2}, 4, 0).unwrap();
                 PipelineRegistry reg = PipelineRegistry.create().unwrap()) {
                assertEquals(0, reg.routeCount().unwrap());

                reg.registerAutoregressive("/ar", bundle, greedy, stop, 42L).unwrap();
                reg.registerEncoder("/enc", bundle, NativeServe.SYNOP_SERVE_POOLING_MEAN, true)
                        .unwrap();
                reg.registerDenoisingFlow("/flow", bundle, 1L, 4L, 16L, 16, 1.0f).unwrap();
                reg.registerDiscreteDiffusion("/diff", bundle, 32, 16, 4, 0, 42L).unwrap();
                reg.registerWorldRollout("/world", bundle).unwrap();
                reg.registerRealtimeControl(
                        "/ctrl",
                        bundle,
                        new float[] {-1.0f, -1.0f},
                        new float[] {1.0f, 1.0f},
                        50.0f,
                        4).unwrap();

                assertEquals(6, reg.routeCount().unwrap());

                RouteKindResult arKind = reg.routeKind("/ar").unwrap();
                assertTrue(arKind.found());
                assertEquals(NativeServe.SYNOP_SERVE_PIPELINE_AUTOREGRESSIVE, arKind.pipelineKind());

                RouteKindResult encKind = reg.routeKind("/enc").unwrap();
                assertTrue(encKind.found());
                assertEquals(NativeServe.SYNOP_SERVE_PIPELINE_ENCODER, encKind.pipelineKind());

                RouteKindResult missing = reg.routeKind("/missing").unwrap();
                assertFalse(missing.found());

                // Execute encoder pipeline on a live 3D [B, S, D] hidden input tensor
                try (Tensor hidden = Tensor.zerosF32(new long[] {1L, 4L, 16L}).unwrap()) {
                    PipelineExecuteResult execRes = reg.executeTensor(
                            "/enc", hidden, 9001L, 1, 8).unwrap();
                    assertEquals(
                            NativeServe.SYNOP_SERVE_PIPELINE_ENCODER,
                            execRes.info().pipelineKind());
                    assertTrue(execRes.info().stepsExecuted() >= 1);
                }
            }

            // ServingEngine
            try (ServingEngine engine = ServingEngine.create(
                    "synop-tiny-llama", bundle, kvMgr, radix, tele, gov, 32).unwrap()) {
                assertTrue(engine.isValid());
                assertEquals("synop-tiny-llama", engine.modelId().unwrap());
                assertTrue(engine.activeWeightGen().unwrap() >= 1L);
                SloSnapshot slo = engine.sloSnapshot().unwrap();
                assertTrue(slo.capturedAtNs() > 0L);
                assertTrue(engine.gracefulDrain(1000L).unwrap());
            }
        }
    }

    @Test
    void decisionScoringCalibrationNewtonAndEscalationGateWorkLive() {
        // 1. scoreDecisionCandidates (Choice & OrdinalScore modes)
        double[] logScores = {0.2, 2.5, -0.5};
        DecisionScoreResult choice = Serve.scoreDecisionCandidates(logScores, 1.0, null).unwrap();
        assertEquals(1L, choice.summary().bestIndex());
        assertEquals(3, choice.probabilities().length);
        double probSum = choice.probabilities()[0] + choice.probabilities()[1] + choice.probabilities()[2];
        assertEquals(1.0, probSum, 1e-12);
        assertEquals(0.0, choice.summary().expectedScore(), 1e-12);

        double[] levels = {1.0, 3.0, 5.0};
        DecisionScoreResult ordinal = Serve.scoreDecisionCandidates(logScores, 1.0, levels).unwrap();
        assertEquals(1L, ordinal.summary().bestIndex());
        assertTrue(ordinal.summary().expectedScore() > 2.5 && ordinal.summary().expectedScore() < 3.5);
        assertTrue(ordinal.summary().confidence() > 0.7 && ordinal.summary().margin() > 0.5);

        // 2. computeCalibrationMetrics
        double[] probsFlat = {
                0.9, 0.05, 0.05,
                0.1, 0.8, 0.1,
                0.2, 0.2, 0.6
        };
        long[] calTargets = {0L, 1L, 2L};
        CalibrationMetrics metrics = Serve.computeCalibrationMetrics(
                probsFlat, 3L, 3L, calTargets, 5L).unwrap();
        assertEquals(3L, metrics.sampleCount());
        assertEquals(1.0, metrics.accuracy(), 1e-12);
        assertTrue(Double.isFinite(metrics.ece()) && metrics.ece() >= 0.0);
        assertTrue(Double.isFinite(metrics.mce()) && metrics.mce() >= 0.0);
        assertTrue(Double.isFinite(metrics.brierScore()) && metrics.brierScore() >= 0.0);
        assertTrue(Double.isFinite(metrics.nll()) && metrics.nll() >= 0.0);

        // 3. fitTemperatureNewton on overconfident logits -> T > 1.0
        double[] logitsFlat = {
                4.0, 0.0, 0.0,
                0.0, 4.0, 0.0,
                4.0, 0.0, 0.0,
                0.0, 0.0, 4.0
        };
        long[] fitTargets = {0L, 1L, 2L, 2L};
        double fittedT = Serve.fitTemperatureNewton(logitsFlat, 4L, 3L, fitTargets, 64L).unwrap();
        assertTrue(Double.isFinite(fittedT) && fittedT > 1.0);

        // 4. evaluateEscalationGate (fast-accept vs escalate)
        EscalationResult sharpEsc = Serve.evaluateEscalationGate(
                new double[] {0.92, 0.05, 0.03}, 0.75, 0.20, 0.60).unwrap();
        assertTrue(sharpEsc.fastAccepted());
        assertEquals(0, sharpEsc.reasonBits());

        EscalationResult flatEsc = Serve.evaluateEscalationGate(
                new double[] {0.36, 0.34, 0.30}, 0.75, 0.20, 0.60).unwrap();
        assertFalse(flatEsc.fastAccepted());
        int expectedBits = NativeServe.SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE
                | NativeServe.SYNOP_SERVE_ESCALATE_NARROW_MARGIN
                | NativeServe.SYNOP_SERVE_ESCALATE_HIGH_ENTROPY;
        assertEquals(expectedBits, flatEsc.reasonBits());

        assertTrue(Serve.scoreDecisionCandidates(new double[] {1.0}, 1.0, null).isErr());
    }

    @Test
    void recurrentKvEffectiveSlotsModesAndValidationWorkLive() {
        assertEquals(4L, Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.PER_LOOP, 4L).unwrap());
        assertEquals(1L, Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.LAST_LOOP, 4L).unwrap());
        assertTrue(Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.PER_LOOP, 0L).isErr());
        assertTrue(Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.LAST_LOOP, 0L).isErr());
        assertTrue(Serve.recurrentKvEffectiveSlots(2, 4L).isErr());
    }
}
