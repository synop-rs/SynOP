package rs.synop.linalg;

/**
 * Live GPU linalg &amp; Krylov telemetry counters ({@code SynopLinalgTelemetryInfo}).
 */
public record LinalgTelemetryInfo(
        long cusolverHandleCreates,
        long cusolverSvdCalls,
        long gpuKrylovKernelLaunches) {}
