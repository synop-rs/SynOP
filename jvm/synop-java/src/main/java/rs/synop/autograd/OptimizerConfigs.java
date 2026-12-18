package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import rs.synop.nativeabi.NativeAutograd;

/**
 * Immutable configuration records for the complete 12-optimizer suite in {@code synop_c_autograd.h}.
 */
public final class OptimizerConfigs {
    private OptimizerConfigs() {}

    public record AdamWConfig(
            float lr, float beta1, float beta2, float eps, float weightDecay, boolean amsgrad) {
        public static AdamWConfig defaults() {
            return new AdamWConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 1e-2f, false);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.ADAMW_CONFIG_LAYOUT);
            NativeAutograd.VH_ADAMW_LR.set(seg, 0L, lr);
            NativeAutograd.VH_ADAMW_BETA1.set(seg, 0L, beta1);
            NativeAutograd.VH_ADAMW_BETA2.set(seg, 0L, beta2);
            NativeAutograd.VH_ADAMW_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_ADAMW_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_ADAMW_AMSGRAD.set(seg, 0L, (byte) (amsgrad ? 1 : 0));
            return seg;
        }
    }

    public record AdamConfig(
            float lr, float beta1, float beta2, float eps, float weightDecay, boolean amsgrad) {
        public static AdamConfig defaults() {
            return new AdamConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, false);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.ADAM_CONFIG_LAYOUT);
            NativeAutograd.VH_ADAM_LR.set(seg, 0L, lr);
            NativeAutograd.VH_ADAM_BETA1.set(seg, 0L, beta1);
            NativeAutograd.VH_ADAM_BETA2.set(seg, 0L, beta2);
            NativeAutograd.VH_ADAM_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_ADAM_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_ADAM_AMSGRAD.set(seg, 0L, (byte) (amsgrad ? 1 : 0));
            return seg;
        }
    }

    public record SgdConfig(float lr, float momentum, float weightDecay, boolean nesterov) {
        public static SgdConfig defaults() {
            return new SgdConfig(1e-2f, 0.0f, 0.0f, false);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.SGD_CONFIG_LAYOUT);
            NativeAutograd.VH_SGD_LR.set(seg, 0L, lr);
            NativeAutograd.VH_SGD_MOMENTUM.set(seg, 0L, momentum);
            NativeAutograd.VH_SGD_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_SGD_NESTEROV.set(seg, 0L, (byte) (nesterov ? 1 : 0));
            return seg;
        }
    }

    public record RmspropConfig(
            float lr, float alpha, float eps, float weightDecay, float momentum, boolean centered) {
        public static RmspropConfig defaults() {
            return new RmspropConfig(1e-2f, 0.99f, 1e-8f, 0.0f, 0.0f, false);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.RMSPROP_CONFIG_LAYOUT);
            NativeAutograd.VH_RMSPROP_LR.set(seg, 0L, lr);
            NativeAutograd.VH_RMSPROP_ALPHA.set(seg, 0L, alpha);
            NativeAutograd.VH_RMSPROP_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_RMSPROP_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_RMSPROP_MOMENTUM.set(seg, 0L, momentum);
            NativeAutograd.VH_RMSPROP_CENTERED.set(seg, 0L, (byte) (centered ? 1 : 0));
            return seg;
        }
    }

    public record AdagradConfig(float lr, float lrDecay, float weightDecay, float eps) {
        public static AdagradConfig defaults() {
            return new AdagradConfig(1e-2f, 0.0f, 0.0f, 1e-10f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.ADAGRAD_CONFIG_LAYOUT);
            NativeAutograd.VH_ADAGRAD_LR.set(seg, 0L, lr);
            NativeAutograd.VH_ADAGRAD_LR_DECAY.set(seg, 0L, lrDecay);
            NativeAutograd.VH_ADAGRAD_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_ADAGRAD_EPS.set(seg, 0L, eps);
            return seg;
        }
    }

    public record AdadeltaConfig(float lr, float rho, float eps, float weightDecay) {
        public static AdadeltaConfig defaults() {
            return new AdadeltaConfig(1.0f, 0.9f, 1e-6f, 0.0f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.ADADELTA_CONFIG_LAYOUT);
            NativeAutograd.VH_ADADELTA_LR.set(seg, 0L, lr);
            NativeAutograd.VH_ADADELTA_RHO.set(seg, 0L, rho);
            NativeAutograd.VH_ADADELTA_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_ADADELTA_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            return seg;
        }
    }

    public record NAdamConfig(
            float lr, float beta1, float beta2, float eps, float weightDecay, float momentumDecay) {
        public static NAdamConfig defaults() {
            return new NAdamConfig(2e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, 4e-3f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.NADAM_CONFIG_LAYOUT);
            NativeAutograd.VH_NADAM_LR.set(seg, 0L, lr);
            NativeAutograd.VH_NADAM_BETA1.set(seg, 0L, beta1);
            NativeAutograd.VH_NADAM_BETA2.set(seg, 0L, beta2);
            NativeAutograd.VH_NADAM_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_NADAM_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_NADAM_MOMENTUM_DECAY.set(seg, 0L, momentumDecay);
            return seg;
        }
    }

    public record RAdamConfig(
            float lr, float beta1, float beta2, float eps, float weightDecay) {
        public static RAdamConfig defaults() {
            return new RAdamConfig(1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.RADAM_CONFIG_LAYOUT);
            NativeAutograd.VH_RADAM_LR.set(seg, 0L, lr);
            NativeAutograd.VH_RADAM_BETA1.set(seg, 0L, beta1);
            NativeAutograd.VH_RADAM_BETA2.set(seg, 0L, beta2);
            NativeAutograd.VH_RADAM_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_RADAM_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            return seg;
        }
    }

    public record LionConfig(float lr, float beta1, float beta2, float weightDecay) {
        public static LionConfig defaults() {
            return new LionConfig(1e-4f, 0.9f, 0.99f, 0.0f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.LION_CONFIG_LAYOUT);
            NativeAutograd.VH_LION_LR.set(seg, 0L, lr);
            NativeAutograd.VH_LION_BETA1.set(seg, 0L, beta1);
            NativeAutograd.VH_LION_BETA2.set(seg, 0L, beta2);
            NativeAutograd.VH_LION_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            return seg;
        }
    }

    public record AdafactorConfig(
            float lr, float decayRate, float eps1, float clipThreshold, float weightDecay) {
        public static AdafactorConfig defaults() {
            return new AdafactorConfig(1e-2f, -0.8f, 1e-30f, 1.0f, 0.0f);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.ADAFACTOR_CONFIG_LAYOUT);
            NativeAutograd.VH_ADAFACTOR_LR.set(seg, 0L, lr);
            NativeAutograd.VH_ADAFACTOR_DECAY_RATE.set(seg, 0L, decayRate);
            NativeAutograd.VH_ADAFACTOR_EPS1.set(seg, 0L, eps1);
            NativeAutograd.VH_ADAFACTOR_CLIP_THRESHOLD.set(seg, 0L, clipThreshold);
            NativeAutograd.VH_ADAFACTOR_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            return seg;
        }
    }

    public record MuonConfig(
            float lr,
            float momentum,
            float weightDecay,
            float eps,
            int nsSteps,
            boolean nesterov,
            boolean matchRmsScale) {
        public static MuonConfig defaults() {
            return new MuonConfig(0.02f, 0.95f, 0.0f, 1e-7f, 5, true, true);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.MUON_CONFIG_LAYOUT);
            NativeAutograd.VH_MUON_LR.set(seg, 0L, lr);
            NativeAutograd.VH_MUON_MOMENTUM.set(seg, 0L, momentum);
            NativeAutograd.VH_MUON_WEIGHT_DECAY.set(seg, 0L, weightDecay);
            NativeAutograd.VH_MUON_EPS.set(seg, 0L, eps);
            NativeAutograd.VH_MUON_NS_STEPS.set(seg, 0L, nsSteps);
            NativeAutograd.VH_MUON_NESTEROV.set(seg, 0L, (byte) (nesterov ? 1 : 0));
            NativeAutograd.VH_MUON_MATCH_RMS_SCALE.set(seg, 0L, (byte) (matchRmsScale ? 1 : 0));
            return seg;
        }
    }

    public record LbfgsConfig(
            double lr, double c1Armijo, double tolGrad, int historySize, int maxLineSearch) {
        public static LbfgsConfig defaults() {
            return new LbfgsConfig(1.0, 1e-4, 1e-7, 10, 20);
        }

        MemorySegment toSegment(Arena arena) {
            MemorySegment seg = arena.allocate(NativeAutograd.LBFGS_CONFIG_LAYOUT);
            NativeAutograd.VH_LBFGS_LR.set(seg, 0L, lr);
            NativeAutograd.VH_LBFGS_C1_ARMIJO.set(seg, 0L, c1Armijo);
            NativeAutograd.VH_LBFGS_TOL_GRAD.set(seg, 0L, tolGrad);
            NativeAutograd.VH_LBFGS_HISTORY_SIZE.set(seg, 0L, historySize);
            NativeAutograd.VH_LBFGS_MAX_LINE_SEARCH.set(seg, 0L, maxLineSearch);
            return seg;
        }
    }

    public record LbfgsStepResult(double loss, double gradNorm) {}
}
