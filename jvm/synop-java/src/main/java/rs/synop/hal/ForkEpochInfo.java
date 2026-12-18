package rs.synop.hal;

/**
 * Process PID and fork-epoch stamp ({@code SynopForkEpochInfo}).
 */
public record ForkEpochInfo(
        long generation,
        int pid,
        boolean isValidInCurrentProcess) {}
