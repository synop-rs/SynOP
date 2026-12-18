package rs.synop.compute;

/**
 * Execution receipt returned by {@code synop_compute_dispatch_flash_attn}
 * (mirrors {@code SynopFlashAttnReceipt}, 136 bytes).
 */
public record FlashAttnReceipt(
        int smArch,
        boolean usedExternalPort,
        String backendName,
        String version,
        String archFamily
) {}
