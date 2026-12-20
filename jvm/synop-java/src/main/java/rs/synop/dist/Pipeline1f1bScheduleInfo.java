package rs.synop.dist;

/**
 * Result of {@code synop_dist_pipeline_1f1b_schedule_len} for a single pipeline stage.
 */
public record Pipeline1f1bScheduleInfo(long scheduleLen, long peakInFlight) {}
