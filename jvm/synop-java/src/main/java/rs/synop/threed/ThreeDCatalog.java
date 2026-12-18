package rs.synop.threed;

/**
 * Snapshot of C99 {@code SynopThreeDCatalog} (44 bytes).
 */
public record ThreeDCatalog(
        int pubUseSymbolCount,
        int opFnCount,
        int structCount,
        int cameraIntrinsicsBytes,
        int hashGridConfigBytes,
        int projectedSplatSetBytes,
        int gs3dSceneBytes,
        int nerfModelBytes,
        int pointnet2Bytes,
        int defaultHashGridLevels,
        int defaultHashGridOutDim
) {}
