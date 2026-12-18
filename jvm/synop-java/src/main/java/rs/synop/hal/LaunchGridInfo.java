package rs.synop.hal;

/**
 * Validated 3D kernel launch grid configuration ({@code SynopLaunchGridInfo}).
 */
public record LaunchGridInfo(
        long totalThreads,
        int gridX,
        int gridY,
        int gridZ,
        int blockX,
        int blockY,
        int blockZ,
        int sharedMemBytes,
        boolean hasCluster,
        boolean hasTotalThreads) {

    public int[] grid() {
        return new int[] {gridX, gridY, gridZ};
    }

    public int[] block() {
        return new int[] {blockX, blockY, blockZ};
    }
}
