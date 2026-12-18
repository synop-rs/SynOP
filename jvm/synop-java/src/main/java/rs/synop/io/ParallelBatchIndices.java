package rs.synop.io;

import java.util.Arrays;

/**
 * Flattened batch indices and CSR-style batch offsets from {@code ParallelDataLoader}.
 */
public record ParallelBatchIndices(int[] flatIndices, int[] batchOffsets, int numBatches) {

    public ParallelBatchIndices {
        flatIndices = flatIndices == null ? new int[0] : Arrays.copyOf(flatIndices, flatIndices.length);
        batchOffsets = batchOffsets == null ? new int[0] : Arrays.copyOf(batchOffsets, batchOffsets.length);
    }

    @Override
    public int[] flatIndices() {
        return Arrays.copyOf(flatIndices, flatIndices.length);
    }

    @Override
    public int[] batchOffsets() {
        return Arrays.copyOf(batchOffsets, batchOffsets.length);
    }

    /** Returns the sample indices belonging to batch {@code batchIndex}. */
    public int[] batchAt(int batchIndex) {
        if (batchIndex < 0 || batchIndex >= numBatches) {
            throw new IndexOutOfBoundsException("batchIndex " + batchIndex + " out of range [0, " + numBatches + ")");
        }
        return Arrays.copyOfRange(flatIndices, batchOffsets[batchIndex], batchOffsets[batchIndex + 1]);
    }
}
