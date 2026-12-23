package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Panama FFM downcall {@link MethodHandle} bindings for Layer 1 Algebra (PrimeField, SO3, SE3),
 * Layer 2 Geometry (MetricTensor, wedge), and Layer 3 Analysis (Manifold, Norm, Quadrature)
 * declared in {@code cpp/include/synop/synop_c_autograd.h}.
 */
public final class NativeMathEngines {
    private NativeMathEngines() {}

    public static final MethodHandle SYNOP_ALGEBRA_PRIME_FIELD_MUL = SynopNativeLib.downcall(
            "synop_algebra_prime_field_mul",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ALGEBRA_PRIME_FIELD_INV = SynopNativeLib.downcall(
            "synop_algebra_prime_field_inv",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ALGEBRA_SO3_EXP_MAP = SynopNativeLib.downcall(
            "synop_algebra_so3_exp_map",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ALGEBRA_SO3_LOG_MAP = SynopNativeLib.downcall(
            "synop_algebra_so3_log_map",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GEOMETRY_METRIC_RAISE_INDEX = SynopNativeLib.downcall(
            "synop_geometry_metric_raise_index",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_GEOMETRY_WEDGE_PRODUCT = SynopNativeLib.downcall(
            "synop_geometry_wedge_product",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ANALYSIS_SIMPLEX_PROJECT = SynopNativeLib.downcall(
            "synop_analysis_simplex_project",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ANALYSIS_BIRKHOFF_RIEMANNIAN_STEP = SynopNativeLib.downcall(
            "synop_analysis_birkhoff_riemannian_step",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_ANALYSIS_VECTOR_NORM = SynopNativeLib.downcall(
            "synop_analysis_vector_norm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));
}
