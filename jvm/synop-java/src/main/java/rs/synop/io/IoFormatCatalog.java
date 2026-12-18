package rs.synop.io;

/**
 * Full Layer 2 I/O format metadata and 29-symbol witness ({@code SynopIoFormatCatalog}).
 */
public record IoFormatCatalog(
        int ggmlTypeF32,
        int ggmlTypeF16,
        int ggmlTypeBf16,
        int ggmlTypeQ4_0,
        int ggmlTypeQ8_0,
        int ggmlTypeQ4K,
        int ggmlTypeQ5K,
        int ggmlTypeQ6K,
        int ggmlTypeIq2Xxs,
        int ggufTensorInfoBytes,
        int ggufMetaValueBytes,
        int dataloaderConfigBytes,
        int samplerKindBytes,
        int mmapFileBytes,
        int pubUseSymbolCount) {}
