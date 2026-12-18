package rs.synop.audio;

/**
 * Complex STFT / phase-vocoder output with real and imaginary buffers.
 */
public record ComplexSpectrogram(double[] real, double[] imag, int numFrames, int numBins) {}
