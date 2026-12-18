package rs.synop.io;

import java.util.Arrays;

/**
 * Parsed GGUF v3 tensor descriptor ({@code SynopGgufTensorInfo}).
 */
public record GgufTensorInfo(
        long[] dims,
        long offset,
        long byteLen,
        int rank,
        int ggmlType,
        boolean hasStorageFormat,
        String name,
        String storageFormat) {

    public GgufTensorInfo {
        dims = dims == null ? new long[0] : Arrays.copyOf(dims, dims.length);
    }

    @Override
    public long[] dims() {
        return Arrays.copyOf(dims, dims.length);
    }
}
