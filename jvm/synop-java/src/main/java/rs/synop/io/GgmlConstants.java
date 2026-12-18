package rs.synop.io;

/**
 * Upstream GGML tensor type numeric tags ({@code SynopGgmlConstants}).
 */
public record GgmlConstants(
        int f32,
        int f16,
        int bf16,
        int q4_0,
        int q8_0,
        int q4K,
        int q5K,
        int q6K,
        int iq2Xxs) {}
