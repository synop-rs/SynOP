package rs.synop.hal;

/**
 * Full HAL ABI vtable byte sizes, PJRT constants, and 149-symbol witness count ({@code SynopHalAbiCatalog}).
 */
public record HalAbiCatalog(
        int pjrtBufferTypeF32,
        int pjrtBufferTypeF16,
        int pjrtBufferTypeBf16,
        int pjrtBufferTypeU8,
        int pjrtHostSemanticsImmutable,
        int cudaVtableBytes,
        int cublasltVtableBytes,
        int cufftVtableBytes,
        int hipVtableBytes,
        int metalVtableBytes,
        int vulkanVtableBytes,
        int pjrtVtableBytes,
        int simdVtableBytes,
        int pubUseSymbolCount) {}
