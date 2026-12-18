package rs.synop.translate;

import java.util.Objects;

/**
 * Weight remapping plan JSON and standalone Python safetensors remapping script produced by
 * {@code synop_translate_build_weight_plan}.
 */
public record WeightPlanResult(String planJson, String pythonScript) {
    public WeightPlanResult {
        Objects.requireNonNull(planJson, "planJson");
        Objects.requireNonNull(pythonScript, "pythonScript");
    }
}
