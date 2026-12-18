package rs.synop.linalg;

import java.util.Arrays;

/**
 * Snapshot of {@code synop_tensor::TensorMeta} ({@code SynopTensorMetaInfo}).
 */
public record TensorMetaInfo(
        long[] dims,
        long[] strides,
        long numel,
        long byteOffset,
        long byteLen,
        int rank,
        int flags,
        boolean isContiguous,
        boolean isConjugated,
        boolean isNegated,
        String storageFormat) {

    public TensorMetaInfo {
        dims = dims == null ? new long[0] : Arrays.copyOf(dims, dims.length);
        strides = strides == null ? new long[0] : Arrays.copyOf(strides, strides.length);
    }

    @Override
    public long[] dims() {
        return Arrays.copyOf(dims, dims.length);
    }

    @Override
    public long[] strides() {
        return Arrays.copyOf(strides, strides.length);
    }
}
