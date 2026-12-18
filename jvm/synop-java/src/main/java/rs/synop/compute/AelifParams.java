package rs.synop.compute;

/**
 * Adaptive Exponential Leaky Integrate-and-Fire (AdEx / AELIF) neuron parameters
 * (mirrors {@code SynopAelifParams}, 48 bytes).
 */
public record AelifParams(
        float cMem,
        float gLeak,
        float eLeak,
        float vThresh,
        float deltaT,
        float vPeak,
        float vReset,
        float tauW,
        float aSubthresh,
        float bSpikeAdapt,
        float dt,
        float expClamp
) {}
