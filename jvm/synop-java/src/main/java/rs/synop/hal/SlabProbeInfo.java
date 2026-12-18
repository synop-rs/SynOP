package rs.synop.hal;

/**
 * Probe result from {@link NumaSlabAllocator#probeAllocate} ({@code SynopSlabProbeInfo}).
 */
public record SlabProbeInfo(
        long byteLen,
        long cacheHits,
        long osMmaps,
        String backing) {}
