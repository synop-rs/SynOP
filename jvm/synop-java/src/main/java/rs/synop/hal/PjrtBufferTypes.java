package rs.synop.hal;

/**
 * PJRT C API buffer type enum codes ({@code SynopPjrtBufferTypes}).
 */
public record PjrtBufferTypes(
        int f32,
        int f16,
        int bf16,
        int u8) {}
