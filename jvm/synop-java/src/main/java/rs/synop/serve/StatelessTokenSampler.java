package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.ServeOutputs.SampledTokenInfo;

/**
 * RAII wrapper over {@code SynopServeTokenSamplerHandle} (stateless Philox token sampler).
 */
public final class StatelessTokenSampler implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private StatelessTokenSampler(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<StatelessTokenSampler> create(long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_TOKEN_SAMPLER_NEW.invokeExact(seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new StatelessTokenSampler(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_TOKEN_SAMPLER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SampledTokenInfo> step(float[] logits, SamplingParams params) {
        return step(logits, params, 1L, 0L, 0, 0.0f, null, null, null, 0);
    }

    public SynopResult<SampledTokenInfo> step(
            float[] logits,
            SamplingParams params,
            long seqId,
            long stepIndex,
            int generatedLen,
            float prevCumLogprob,
            int[] historyTokens,
            int[] eosTokenIds,
            GrammarFSM grammar,
            int grammarStateId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment logitsSeg = (logits == null || logits.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, logits);
            long vocabSize = logits == null ? 0L : logits.length;
            MemorySegment paramsSeg = params == null ? MemorySegment.NULL : params.toNative(arena);
            MemorySegment histSeg = (historyTokens == null || historyTokens.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, historyTokens);
            long histLen = historyTokens == null ? 0L : historyTokens.length;
            MemorySegment eosSeg = (eosTokenIds == null || eosTokenIds.length == 0)
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, eosTokenIds);
            long eosLen = eosTokenIds == null ? 0L : eosTokenIds.length;
            MemorySegment grammarPtr = grammar == null ? MemorySegment.NULL : grammar.rawHandle();
            MemorySegment outInfo = arena.allocate(NativeServe.SAMPLED_TOKEN_INFO_LAYOUT);
            int status = (int) NativeServe.SYNOP_SERVE_TOKEN_SAMPLER_STEP.invokeExact(
                    handle.get(), logitsSeg, vocabSize, paramsSeg, seqId, stepIndex,
                    generatedLen, prevCumLogprob, histSeg, histLen, eosSeg, eosLen,
                    grammarPtr, grammarStateId, outInfo);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(SampledTokenInfo.fromNative(outInfo));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
