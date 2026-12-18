package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;

/**
 * Sampling parameters matching C99 {@code SynopServeSamplingParams} (48 bytes).
 */
public record SamplingParams(
        long seed,
        float temperature,
        float topP,
        float minP,
        float repetitionPenalty,
        float presencePenalty,
        float frequencyPenalty,
        int topK,
        int maxNewTokens,
        int minNewTokens,
        int flags
) {
    public static SynopResult<SamplingParams> greedy(int maxNewTokens) {
        return Serve.samplingParamsGreedy(maxNewTokens);
    }

    public static SynopResult<SamplingParams> stochastic(
            long seed,
            float temperature,
            int topK,
            float topP,
            int maxNewTokens,
            float minP,
            float repetitionPenalty) {
        return Serve.samplingParamsStochastic(
                seed, temperature, topK, topP, maxNewTokens, minP, repetitionPenalty);
    }

    public SynopResult<Boolean> validate() {
        return Serve.samplingParamsValidate(this);
    }

    MemorySegment toNative(Arena arena) {
        MemorySegment seg = arena.allocate(NativeServe.SAMPLING_PARAMS_LAYOUT);
        NativeServe.VH_SP_SEED.set(seg, 0L, seed);
        NativeServe.VH_SP_TEMPERATURE.set(seg, 0L, temperature);
        NativeServe.VH_SP_TOP_P.set(seg, 0L, topP);
        NativeServe.VH_SP_MIN_P.set(seg, 0L, minP);
        NativeServe.VH_SP_REPETITION_PENALTY.set(seg, 0L, repetitionPenalty);
        NativeServe.VH_SP_PRESENCE_PENALTY.set(seg, 0L, presencePenalty);
        NativeServe.VH_SP_FREQUENCY_PENALTY.set(seg, 0L, frequencyPenalty);
        NativeServe.VH_SP_TOP_K.set(seg, 0L, topK);
        NativeServe.VH_SP_MAX_NEW_TOKENS.set(seg, 0L, maxNewTokens);
        NativeServe.VH_SP_MIN_NEW_TOKENS.set(seg, 0L, minNewTokens);
        NativeServe.VH_SP_FLAGS.set(seg, 0L, flags);
        return seg;
    }

    static SamplingParams fromNative(MemorySegment seg) {
        return new SamplingParams(
                (long) NativeServe.VH_SP_SEED.get(seg, 0L),
                (float) NativeServe.VH_SP_TEMPERATURE.get(seg, 0L),
                (float) NativeServe.VH_SP_TOP_P.get(seg, 0L),
                (float) NativeServe.VH_SP_MIN_P.get(seg, 0L),
                (float) NativeServe.VH_SP_REPETITION_PENALTY.get(seg, 0L),
                (float) NativeServe.VH_SP_PRESENCE_PENALTY.get(seg, 0L),
                (float) NativeServe.VH_SP_FREQUENCY_PENALTY.get(seg, 0L),
                (int) NativeServe.VH_SP_TOP_K.get(seg, 0L),
                (int) NativeServe.VH_SP_MAX_NEW_TOKENS.get(seg, 0L),
                (int) NativeServe.VH_SP_MIN_NEW_TOKENS.get(seg, 0L),
                (int) NativeServe.VH_SP_FLAGS.get(seg, 0L));
    }
}
