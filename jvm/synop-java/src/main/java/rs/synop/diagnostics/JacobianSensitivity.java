package rs.synop.diagnostics;

/**
 * Per-input column L2 sensitivities and per-output row L2 sensitivities of a Jacobian matrix.
 */
public record JacobianSensitivity(double[] inputSensitivities, double[] outputSensitivities) {
    public JacobianSensitivity {
        inputSensitivities = inputSensitivities == null ? new double[0] : inputSensitivities.clone();
        outputSensitivities = outputSensitivities == null ? new double[0] : outputSensitivities.clone();
    }

    @Override
    public double[] inputSensitivities() {
        return inputSensitivities.clone();
    }

    @Override
    public double[] outputSensitivities() {
        return outputSensitivities.clone();
    }
}
