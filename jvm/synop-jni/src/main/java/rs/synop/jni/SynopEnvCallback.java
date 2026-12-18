package rs.synop.jni;

/**
 * Callback interface bridged via a native {@code JavaVM} global reference into Rust
 * {@code synop_rl_sync_vec_env_*}.
 */
public interface SynopEnvCallback {
    /** Index in {@code outRewardAndFlags} holding the scalar step reward. */
    int OUT_REWARD_INDEX = 0;

    /** Index in {@code outRewardAndFlags} holding the terminated flag ({@code != 0.0f} means true). */
    int OUT_TERMINATED_INDEX = 1;

    /** Index in {@code outRewardAndFlags} holding the truncated flag ({@code != 0.0f} means true). */
    int OUT_TRUNCATED_INDEX = 2;

    /** Minimum length of {@code outRewardAndFlags}. */
    int OUT_REWARD_AND_FLAGS_LEN = 3;

    /**
     * Resets environment {@code envIndex} and fills {@code outObs} (length {@code obsDim}).
     *
     * @param envIndex zero-based environment index in the vectorized environment
     * @param hasSeed whether {@code seed} was provided
     * @param seed optional reset seed (valid when {@code hasSeed} is true)
     * @param outObs output observation buffer of length {@code obsDim}
     * @return {@link SynopJniBridge#SYNOP_OK} on success, or a non-zero {@code SynopStatus} code on error
     */
    int onReset(int envIndex, boolean hasSeed, long seed, float[] outObs);

    /**
     * Steps environment {@code envIndex} with {@code action} (length {@code actionDim}), filling
     * {@code outObs} (length {@code obsDim}) and {@code outRewardAndFlags} (length 3:
     * {@code [reward, terminated ? 1.0f : 0.0f, truncated ? 1.0f : 0.0f]}).
     *
     * @param envIndex zero-based environment index in the vectorized environment
     * @param action action vector of length {@code actionDim}
     * @param outObs output next-observation buffer of length {@code obsDim}
     * @param outRewardAndFlags output buffer of length 3 for {@code [reward, terminated, truncated]}
     * @return {@link SynopJniBridge#SYNOP_OK} on success, or a non-zero {@code SynopStatus} code on error
     */
    int onStep(int envIndex, float[] action, float[] outObs, float[] outRewardAndFlags);
}
