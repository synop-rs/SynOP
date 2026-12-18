package rs.synop.threed;

import rs.synop.core.Tensor;

/**
 * Output records for SynOP Layer 3 3D &amp; Neural Rendering operations.
 */
public final class ThreeDOutputs {
    private ThreeDOutputs() {}

    public record RasterizeOutput(Tensor image, Tensor transmittance) implements AutoCloseable {
        @Override
        public void close() {
            if (image != null) {
                image.close();
            }
            if (transmittance != null) {
                transmittance.close();
            }
        }
    }

    public record RasterizeGradsTensor(
            Tensor dMeans2d,
            Tensor dConics,
            Tensor dColors,
            Tensor dOpacities
    ) implements AutoCloseable {
        @Override
        public void close() {
            if (dMeans2d != null) {
                dMeans2d.close();
            }
            if (dConics != null) {
                dConics.close();
            }
            if (dColors != null) {
                dColors.close();
            }
            if (dOpacities != null) {
                dOpacities.close();
            }
        }
    }

    public record RasterizeGradsFlat(
            float[] dMeans2d,
            float[] dConics,
            float[] dColors,
            float[] dOpacities
    ) {}

    public record SceneRenderOutput(
            Tensor image,
            Tensor transmittance,
            ProjectedSplatSet projected
    ) implements AutoCloseable {
        @Override
        public void close() {
            if (image != null) {
                image.close();
            }
            if (transmittance != null) {
                transmittance.close();
            }
            if (projected != null) {
                projected.close();
            }
        }
    }

    public record DensifyPruneStats(long added, long pruned) {}

    public record NerfRenderOutputTensor(
            Tensor rgb,
            Tensor depth,
            Tensor acc,
            Tensor weights
    ) implements AutoCloseable {
        @Override
        public void close() {
            if (rgb != null) {
                rgb.close();
            }
            if (depth != null) {
                depth.close();
            }
            if (acc != null) {
                acc.close();
            }
            if (weights != null) {
                weights.close();
            }
        }
    }

    public record NerfRenderOutputFlat(
            float[] rgb,
            float[] depth,
            float[] acc,
            float[] weights
    ) {}

    public record NerfRenderGradsTensor(Tensor dSigmas, Tensor dRgbs) implements AutoCloseable {
        @Override
        public void close() {
            if (dSigmas != null) {
                dSigmas.close();
            }
            if (dRgbs != null) {
                dRgbs.close();
            }
        }
    }

    public record NerfRenderGradsFlat(float[] dSigmas, float[] dRgbs) {}

    public record NerfQueryPointsOutput(float[] sigmas, float[] rgbs) {}

    public record NerfRaysRenderOutput(Tensor rgb, Tensor depth, Tensor acc) implements AutoCloseable {
        @Override
        public void close() {
            if (rgb != null) {
                rgb.close();
            }
            if (depth != null) {
                depth.close();
            }
            if (acc != null) {
                acc.close();
            }
        }
    }

    public record PointNet2Output(
            Tensor centroidCoords,
            Tensor pooledFeatures,
            int[] centroidIndices
    ) implements AutoCloseable {
        @Override
        public void close() {
            if (centroidCoords != null) {
                centroidCoords.close();
            }
            if (pooledFeatures != null) {
                pooledFeatures.close();
            }
        }
    }
}
