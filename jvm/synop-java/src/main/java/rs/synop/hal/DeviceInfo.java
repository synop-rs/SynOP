package rs.synop.hal;

/**
 * Hardware device capabilities table snapshot ({@code SynopDeviceInfo}).
 */
public record DeviceInfo(
        long totalMemoryBytes,
        long vmmGranularityBytes,
        int deviceId,
        int computeMajor,
        int computeMinor,
        int warpSize,
        int computeUnitCount,
        int sharedMemPerBlockBytes,
        int cacheLineBytes,
        int deviceKindCode,
        GpuArchProfileInfo archProfile,
        String name,
        String kind) {}
