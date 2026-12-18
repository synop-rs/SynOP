package rs.synop.autograd;

/**
 * Scalar loss value and tape node identifier returned by {@link Tape} loss operations
 * (mirrors {@code SynopTapeLossNode}).
 */
public record TapeLossNode(double loss, int nodeId) {}
