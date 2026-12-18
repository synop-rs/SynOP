package rs.synop.audio;

/**
 * Output of {@link Audio#mfcc}.
 */
public record MfccOutput(float[] data, int numFrames) {}
