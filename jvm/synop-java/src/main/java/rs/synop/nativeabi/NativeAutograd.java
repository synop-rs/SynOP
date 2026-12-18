package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts, callback {@link FunctionDescriptor}s, and downcall
 * {@link MethodHandle} bindings for {@code cpp/include/synop/synop_c_autograd.h}
 * (17 C99 POD structs, 5 callback types, 186 functions).
 */
public final class NativeAutograd {
    private NativeAutograd() {}

    // =========================================================================
    // Loss Reduction Tag Constants (matching synop_c_autograd.h)
    // =========================================================================

    public static final int SYNOP_REDUCTION_MEAN = 0;
    public static final int SYNOP_REDUCTION_SUM = 1;
    public static final int SYNOP_REDUCTION_NONE = 2;

    // =========================================================================
    // Panama FFM Upcall FunctionDescriptors (5 C99 callback typedefs)
    // =========================================================================

    /** {@code SynopStatus (*SynopDualFn)(const SynopDualTensorHandle*, void*, SynopDualTensorHandle**)} */
    public static final FunctionDescriptor DUAL_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopLbfgsEvalFn)(const double*, size_t, void*, double*, double*)} */
    public static final FunctionDescriptor LBFGS_EVAL_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopTensorUnaryFn)(const SynopTensorHandle*, void*, SynopTensorHandle**)} */
    public static final FunctionDescriptor TENSOR_UNARY_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopOdeDynamicsFn)(const SynopTensorHandle*, float, void*, SynopTensorHandle**)} */
    public static final FunctionDescriptor ODE_DYNAMICS_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    /** {@code SynopStatus (*SynopOdeVjpFn)(const SynopTensorHandle*, const SynopTensorHandle*, float, void*, SynopTensorHandle**)} */
    public static final FunctionDescriptor ODE_VJP_FN_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS,
            ValueLayout.ADDRESS);

    // =========================================================================
    // C99 POD Struct Layouts (17/17 verified against SYNOP_STATIC_ASSERT)
    // =========================================================================

    /** 1. {@code SynopTapeLossNode}: 16 bytes, align 8. */
    public static final StructLayout TAPE_LOSS_NODE_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_INT.withName("node_id"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_LOSS_NODE_LOSS =
            TAPE_LOSS_NODE_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_LOSS_NODE_ID =
            TAPE_LOSS_NODE_LAYOUT.varHandle(PathElement.groupElement("node_id"));

    /** 2. {@code SynopAdamWConfig}: 24 bytes, align 4. */
    public static final StructLayout ADAMW_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("beta1"),
            ValueLayout.JAVA_FLOAT.withName("beta2"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_BYTE.withName("amsgrad"),
            MemoryLayout.paddingLayout(3)
    );
    public static final VarHandle VH_ADAMW_LR = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_ADAMW_BETA1 = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta1"));
    public static final VarHandle VH_ADAMW_BETA2 = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta2"));
    public static final VarHandle VH_ADAMW_EPS = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_ADAMW_WEIGHT_DECAY = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_ADAMW_AMSGRAD = ADAMW_CONFIG_LAYOUT.varHandle(PathElement.groupElement("amsgrad"));

    /** 3. {@code SynopAdamConfig}: 24 bytes, align 4. */
    public static final StructLayout ADAM_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("beta1"),
            ValueLayout.JAVA_FLOAT.withName("beta2"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_BYTE.withName("amsgrad"),
            MemoryLayout.paddingLayout(3)
    );
    public static final VarHandle VH_ADAM_LR = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_ADAM_BETA1 = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta1"));
    public static final VarHandle VH_ADAM_BETA2 = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta2"));
    public static final VarHandle VH_ADAM_EPS = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_ADAM_WEIGHT_DECAY = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_ADAM_AMSGRAD = ADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("amsgrad"));

    /** 4. {@code SynopSgdConfig}: 16 bytes, align 4. */
    public static final StructLayout SGD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("momentum"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_BYTE.withName("nesterov"),
            MemoryLayout.paddingLayout(3)
    );
    public static final VarHandle VH_SGD_LR = SGD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_SGD_MOMENTUM = SGD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("momentum"));
    public static final VarHandle VH_SGD_WEIGHT_DECAY = SGD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_SGD_NESTEROV = SGD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("nesterov"));

    /** 5. {@code SynopRmspropConfig}: 24 bytes, align 4. */
    public static final StructLayout RMSPROP_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("alpha"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_FLOAT.withName("momentum"),
            ValueLayout.JAVA_BYTE.withName("centered"),
            MemoryLayout.paddingLayout(3)
    );
    public static final VarHandle VH_RMSPROP_LR = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_RMSPROP_ALPHA = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("alpha"));
    public static final VarHandle VH_RMSPROP_EPS = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_RMSPROP_WEIGHT_DECAY = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_RMSPROP_MOMENTUM = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("momentum"));
    public static final VarHandle VH_RMSPROP_CENTERED = RMSPROP_CONFIG_LAYOUT.varHandle(PathElement.groupElement("centered"));

    /** 6. {@code SynopAdagradConfig}: 16 bytes, align 4. */
    public static final StructLayout ADAGRAD_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("lr_decay"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_FLOAT.withName("eps")
    );
    public static final VarHandle VH_ADAGRAD_LR = ADAGRAD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_ADAGRAD_LR_DECAY = ADAGRAD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr_decay"));
    public static final VarHandle VH_ADAGRAD_WEIGHT_DECAY = ADAGRAD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_ADAGRAD_EPS = ADAGRAD_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));

    /** 7. {@code SynopAdadeltaConfig}: 16 bytes, align 4. */
    public static final StructLayout ADADELTA_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("rho"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay")
    );
    public static final VarHandle VH_ADADELTA_LR = ADADELTA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_ADADELTA_RHO = ADADELTA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("rho"));
    public static final VarHandle VH_ADADELTA_EPS = ADADELTA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_ADADELTA_WEIGHT_DECAY = ADADELTA_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));

    /** 8. {@code SynopNAdamConfig}: 24 bytes, align 4. */
    public static final StructLayout NADAM_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("beta1"),
            ValueLayout.JAVA_FLOAT.withName("beta2"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_FLOAT.withName("momentum_decay")
    );
    public static final VarHandle VH_NADAM_LR = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_NADAM_BETA1 = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta1"));
    public static final VarHandle VH_NADAM_BETA2 = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta2"));
    public static final VarHandle VH_NADAM_EPS = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_NADAM_WEIGHT_DECAY = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_NADAM_MOMENTUM_DECAY = NADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("momentum_decay"));

    /** 9. {@code SynopRAdamConfig}: 20 bytes, align 4. */
    public static final StructLayout RADAM_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("beta1"),
            ValueLayout.JAVA_FLOAT.withName("beta2"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay")
    );
    public static final VarHandle VH_RADAM_LR = RADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_RADAM_BETA1 = RADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta1"));
    public static final VarHandle VH_RADAM_BETA2 = RADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta2"));
    public static final VarHandle VH_RADAM_EPS = RADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_RADAM_WEIGHT_DECAY = RADAM_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));

    /** 10. {@code SynopLionConfig}: 16 bytes, align 4. */
    public static final StructLayout LION_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("beta1"),
            ValueLayout.JAVA_FLOAT.withName("beta2"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay")
    );
    public static final VarHandle VH_LION_LR = LION_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_LION_BETA1 = LION_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta1"));
    public static final VarHandle VH_LION_BETA2 = LION_CONFIG_LAYOUT.varHandle(PathElement.groupElement("beta2"));
    public static final VarHandle VH_LION_WEIGHT_DECAY = LION_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));

    /** 11. {@code SynopAdafactorConfig}: 20 bytes, align 4. */
    public static final StructLayout ADAFACTOR_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("decay_rate"),
            ValueLayout.JAVA_FLOAT.withName("eps1"),
            ValueLayout.JAVA_FLOAT.withName("clip_threshold"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay")
    );
    public static final VarHandle VH_ADAFACTOR_LR = ADAFACTOR_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_ADAFACTOR_DECAY_RATE = ADAFACTOR_CONFIG_LAYOUT.varHandle(PathElement.groupElement("decay_rate"));
    public static final VarHandle VH_ADAFACTOR_EPS1 = ADAFACTOR_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps1"));
    public static final VarHandle VH_ADAFACTOR_CLIP_THRESHOLD = ADAFACTOR_CONFIG_LAYOUT.varHandle(PathElement.groupElement("clip_threshold"));
    public static final VarHandle VH_ADAFACTOR_WEIGHT_DECAY = ADAFACTOR_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));

    /** 12. {@code SynopMuonConfig}: 24 bytes, align 4. */
    public static final StructLayout MUON_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("lr"),
            ValueLayout.JAVA_FLOAT.withName("momentum"),
            ValueLayout.JAVA_FLOAT.withName("weight_decay"),
            ValueLayout.JAVA_FLOAT.withName("eps"),
            ValueLayout.JAVA_INT.withName("ns_steps"),
            ValueLayout.JAVA_BYTE.withName("nesterov"),
            ValueLayout.JAVA_BYTE.withName("match_rms_scale"),
            MemoryLayout.paddingLayout(2)
    );
    public static final VarHandle VH_MUON_LR = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_MUON_MOMENTUM = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("momentum"));
    public static final VarHandle VH_MUON_WEIGHT_DECAY = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("weight_decay"));
    public static final VarHandle VH_MUON_EPS = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("eps"));
    public static final VarHandle VH_MUON_NS_STEPS = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("ns_steps"));
    public static final VarHandle VH_MUON_NESTEROV = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("nesterov"));
    public static final VarHandle VH_MUON_MATCH_RMS_SCALE = MUON_CONFIG_LAYOUT.varHandle(PathElement.groupElement("match_rms_scale"));

    /** 13. {@code SynopLbfgsConfig}: 32 bytes, align 8. */
    public static final StructLayout LBFGS_CONFIG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("lr"),
            ValueLayout.JAVA_DOUBLE.withName("c1_armijo"),
            ValueLayout.JAVA_DOUBLE.withName("tol_grad"),
            ValueLayout.JAVA_INT.withName("history_size"),
            ValueLayout.JAVA_INT.withName("max_line_search")
    );
    public static final VarHandle VH_LBFGS_LR = LBFGS_CONFIG_LAYOUT.varHandle(PathElement.groupElement("lr"));
    public static final VarHandle VH_LBFGS_C1_ARMIJO = LBFGS_CONFIG_LAYOUT.varHandle(PathElement.groupElement("c1_armijo"));
    public static final VarHandle VH_LBFGS_TOL_GRAD = LBFGS_CONFIG_LAYOUT.varHandle(PathElement.groupElement("tol_grad"));
    public static final VarHandle VH_LBFGS_HISTORY_SIZE = LBFGS_CONFIG_LAYOUT.varHandle(PathElement.groupElement("history_size"));
    public static final VarHandle VH_LBFGS_MAX_LINE_SEARCH = LBFGS_CONFIG_LAYOUT.varHandle(PathElement.groupElement("max_line_search"));

    /** 14. {@code SynopLbfgsStepResult}: 16 bytes, align 8. */
    public static final StructLayout LBFGS_STEP_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("loss"),
            ValueLayout.JAVA_DOUBLE.withName("grad_norm")
    );
    public static final VarHandle VH_LBFGS_RES_LOSS = LBFGS_STEP_RESULT_LAYOUT.varHandle(PathElement.groupElement("loss"));
    public static final VarHandle VH_LBFGS_RES_GRAD_NORM = LBFGS_STEP_RESULT_LAYOUT.varHandle(PathElement.groupElement("grad_norm"));

    /** 15. {@code SynopFixedPointInfo}: 16 bytes, align 8. */
    public static final StructLayout FIXED_POINT_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("residual"),
            ValueLayout.JAVA_INT.withName("iterations"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_FP_RESIDUAL = FIXED_POINT_INFO_LAYOUT.varHandle(PathElement.groupElement("residual"));
    public static final VarHandle VH_FP_ITERATIONS = FIXED_POINT_INFO_LAYOUT.varHandle(PathElement.groupElement("iterations"));

    /** 16. {@code SynopImplicitVjpInfo}: 16 bytes, align 8. */
    public static final StructLayout IMPLICIT_VJP_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("residual"),
            ValueLayout.JAVA_INT.withName("gmres_iters"),
            MemoryLayout.paddingLayout(4)
    );
    public static final VarHandle VH_VJP_RESIDUAL = IMPLICIT_VJP_INFO_LAYOUT.varHandle(PathElement.groupElement("residual"));
    public static final VarHandle VH_VJP_GMRES_ITERS = IMPLICIT_VJP_INFO_LAYOUT.varHandle(PathElement.groupElement("gmres_iters"));

    /** 17. {@code SynopAutogradRuntimeCatalog}: 24 bytes, align 4. */
    public static final StructLayout AUTOGRAD_RUNTIME_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("exported_symbol_count"),
            ValueLayout.JAVA_INT.withName("optimizer_count"),
            ValueLayout.JAVA_INT.withName("scheduler_count"),
            ValueLayout.JAVA_INT.withName("max_forward_dual_nesting"),
            ValueLayout.JAVA_INT.withName("forward_dual_guard_bytes"),
            ValueLayout.JAVA_INT.withName("diff_level_id_bytes")
    );
    public static final VarHandle VH_CAT_EXPORTED_SYMBOL_COUNT =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("exported_symbol_count"));
    public static final VarHandle VH_CAT_OPTIMIZER_COUNT =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("optimizer_count"));
    public static final VarHandle VH_CAT_SCHEDULER_COUNT =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("scheduler_count"));
    public static final VarHandle VH_CAT_MAX_FORWARD_DUAL_NESTING =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("max_forward_dual_nesting"));
    public static final VarHandle VH_CAT_FORWARD_DUAL_GUARD_BYTES =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("forward_dual_guard_bytes"));
    public static final VarHandle VH_CAT_DIFF_LEVEL_ID_BYTES =
            AUTOGRAD_RUNTIME_CATALOG_LAYOUT.varHandle(PathElement.groupElement("diff_level_id_bytes"));

    // =========================================================================
    // Reusable FunctionDescriptors
    // =========================================================================

    private static final FunctionDescriptor VOID_PTR_DESC =
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS);
    private static final FunctionDescriptor PTR_OUT_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor TAPE_UNARY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor TAPE_BINARY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor TAPE_LOSS_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor OPTIMIZER_NEW_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor DUAL_UNARY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS);
    private static final FunctionDescriptor DUAL_BINARY_DESC =
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS);

    // =========================================================================
    // 1. Reverse-Mode Autograd Tape, TrackedTensor & GradStore (62 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_TRACKED_FREE =
            SynopNativeLib.downcall("synop_autograd_tracked_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TRACKED_ID =
            SynopNativeLib.downcall("synop_autograd_tracked_id", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TRACKED_REQUIRES_GRAD =
            SynopNativeLib.downcall("synop_autograd_tracked_requires_grad", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TRACKED_TENSOR =
            SynopNativeLib.downcall("synop_autograd_tracked_tensor", PTR_OUT_DESC);

    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_STORE_FREE =
            SynopNativeLib.downcall("synop_autograd_grad_store_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_STORE_GET = SynopNativeLib.downcall(
            "synop_autograd_grad_store_get",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_STORE_GET_BY_ID = SynopNativeLib.downcall(
            "synop_autograd_grad_store_get_by_id",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_NEW = SynopNativeLib.downcall(
            "synop_autograd_tape_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_FREE =
            SynopNativeLib.downcall("synop_autograd_tape_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_LEAF = SynopNativeLib.downcall(
            "synop_autograd_tape_leaf",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_ADD =
            SynopNativeLib.downcall("synop_autograd_tape_add", TAPE_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SUB =
            SynopNativeLib.downcall("synop_autograd_tape_sub", TAPE_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_MUL =
            SynopNativeLib.downcall("synop_autograd_tape_mul", TAPE_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_DIV =
            SynopNativeLib.downcall("synop_autograd_tape_div", TAPE_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SCALE = SynopNativeLib.downcall(
            "synop_autograd_tape_scale",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_MATMUL = SynopNativeLib.downcall(
            "synop_autograd_tape_matmul",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_ADD_BIAS = SynopNativeLib.downcall(
            "synop_autograd_tape_add_bias",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_RESHAPE = SynopNativeLib.downcall(
            "synop_autograd_tape_reshape",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_PERMUTE = SynopNativeLib.downcall(
            "synop_autograd_tape_permute",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_CAT = SynopNativeLib.downcall(
            "synop_autograd_tape_cat",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_STACK = SynopNativeLib.downcall(
            "synop_autograd_tape_stack",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SUM_DIM = SynopNativeLib.downcall(
            "synop_autograd_tape_sum_dim",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_MEAN_DIM = SynopNativeLib.downcall(
            "synop_autograd_tape_mean_dim",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_RMSNORM = SynopNativeLib.downcall(
            "synop_autograd_tape_rmsnorm",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_LAYERNORM = SynopNativeLib.downcall(
            "synop_autograd_tape_layernorm",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_GROUPNORM = SynopNativeLib.downcall(
            "synop_autograd_tape_groupnorm",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SOFTMAX =
            SynopNativeLib.downcall("synop_autograd_tape_softmax", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_LOG_SOFTMAX =
            SynopNativeLib.downcall("synop_autograd_tape_log_softmax", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SWIGLU =
            SynopNativeLib.downcall("synop_autograd_tape_swiglu", TAPE_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SDPA = SynopNativeLib.downcall(
            "synop_autograd_tape_sdpa",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_CONV1D = SynopNativeLib.downcall(
            "synop_autograd_tape_conv1d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_CONV2D = SynopNativeLib.downcall(
            "synop_autograd_tape_conv2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_MAX_POOL2D = SynopNativeLib.downcall(
            "synop_autograd_tape_max_pool2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_autograd_tape_avg_pool2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_ADAPTIVE_AVG_POOL2D = SynopNativeLib.downcall(
            "synop_autograd_tape_adaptive_avg_pool2d",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_LIF_STEP = SynopNativeLib.downcall(
            "synop_autograd_tape_lif_step",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SSM_SCAN = SynopNativeLib.downcall(
            "synop_autograd_tape_ssm_scan",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_DROPOUT = SynopNativeLib.downcall(
            "synop_autograd_tape_dropout",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_RELU =
            SynopNativeLib.downcall("synop_autograd_tape_relu", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_GELU =
            SynopNativeLib.downcall("synop_autograd_tape_gelu", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SILU =
            SynopNativeLib.downcall("synop_autograd_tape_silu", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SIGMOID =
            SynopNativeLib.downcall("synop_autograd_tape_sigmoid", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_TANH =
            SynopNativeLib.downcall("synop_autograd_tape_tanh", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_EXP =
            SynopNativeLib.downcall("synop_autograd_tape_exp", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_LOG =
            SynopNativeLib.downcall("synop_autograd_tape_log", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SQRT =
            SynopNativeLib.downcall("synop_autograd_tape_sqrt", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_ABS =
            SynopNativeLib.downcall("synop_autograd_tape_abs", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_NEG =
            SynopNativeLib.downcall("synop_autograd_tape_neg", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SIN =
            SynopNativeLib.downcall("synop_autograd_tape_sin", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_COS =
            SynopNativeLib.downcall("synop_autograd_tape_cos", TAPE_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_POW_SCALAR = SynopNativeLib.downcall(
            "synop_autograd_tape_pow_scalar",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_CLAMP = SynopNativeLib.downcall(
            "synop_autograd_tape_clamp",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_CROSS_ENTROPY_LOSS =
            SynopNativeLib.downcall("synop_autograd_tape_cross_entropy_loss", TAPE_LOSS_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_NLL_LOSS = SynopNativeLib.downcall(
            "synop_autograd_tape_nll_loss",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_BOOLEAN, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_MSE_LOSS =
            SynopNativeLib.downcall("synop_autograd_tape_mse_loss", TAPE_LOSS_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_L1_LOSS =
            SynopNativeLib.downcall("synop_autograd_tape_l1_loss", TAPE_LOSS_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_HUBER_LOSS = SynopNativeLib.downcall(
            "synop_autograd_tape_huber_loss",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_SMOOTH_L1_LOSS = SynopNativeLib.downcall(
            "synop_autograd_tape_smooth_l1_loss",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_BCE_WITH_LOGITS_LOSS =
            SynopNativeLib.downcall("synop_autograd_tape_bce_with_logits_loss", TAPE_LOSS_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_KL_DIV_LOSS =
            SynopNativeLib.downcall("synop_autograd_tape_kl_div_loss", TAPE_LOSS_DESC);

    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_BACKWARD = SynopNativeLib.downcall(
            "synop_autograd_tape_backward",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_TAPE_BACKWARD_FROM_LOSS = SynopNativeLib.downcall(
            "synop_autograd_tape_backward_from_loss",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 2. ParamGroup & OptimizerStateDict (13 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_PARAM_GROUP_NEW = SynopNativeLib.downcall(
            "synop_autograd_param_group_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_PARAM_GROUP_FREE =
            SynopNativeLib.downcall("synop_autograd_param_group_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_PARAM_GROUP_LR =
            SynopNativeLib.downcall("synop_autograd_param_group_lr", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_PARAM_GROUP_WEIGHT_DECAY =
            SynopNativeLib.downcall("synop_autograd_param_group_weight_decay", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_PARAM_GROUP_INDICES = SynopNativeLib.downcall(
            "synop_autograd_param_group_indices",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_NEW = SynopNativeLib.downcall(
            "synop_autograd_state_dict_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_FREE =
            SynopNativeLib.downcall("synop_autograd_state_dict_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_OPTIMIZER_TYPE = SynopNativeLib.downcall(
            "synop_autograd_state_dict_optimizer_type",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_STEP_COUNT =
            SynopNativeLib.downcall("synop_autograd_state_dict_step_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_TENSOR_COUNT =
            SynopNativeLib.downcall("synop_autograd_state_dict_tensor_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_TENSOR_KEY_AT = SynopNativeLib.downcall(
            "synop_autograd_state_dict_tensor_key_at",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_INSERT_TENSOR = SynopNativeLib.downcall(
            "synop_autograd_state_dict_insert_tensor",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_AUTOGRAD_STATE_DICT_GET_TENSOR = SynopNativeLib.downcall(
            "synop_autograd_state_dict_get_tensor",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Complete 12-Optimizer Suite (30 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_ADAMW_NEW =
            SynopNativeLib.downcall("synop_autograd_adamw_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ADAMW_WITH_PARAM_GROUPS = SynopNativeLib.downcall(
            "synop_autograd_adamw_with_param_groups",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_ADAM_NEW =
            SynopNativeLib.downcall("synop_autograd_adam_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_SGD_NEW =
            SynopNativeLib.downcall("synop_autograd_sgd_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_RMSPROP_NEW =
            SynopNativeLib.downcall("synop_autograd_rmsprop_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ADAGRAD_NEW =
            SynopNativeLib.downcall("synop_autograd_adagrad_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ADADELTA_NEW =
            SynopNativeLib.downcall("synop_autograd_adadelta_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_NADAM_NEW =
            SynopNativeLib.downcall("synop_autograd_nadam_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_RADAM_NEW =
            SynopNativeLib.downcall("synop_autograd_radam_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_LION_NEW =
            SynopNativeLib.downcall("synop_autograd_lion_new", OPTIMIZER_NEW_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ADAFACTOR_NEW =
            SynopNativeLib.downcall("synop_autograd_adafactor_new", OPTIMIZER_NEW_DESC);

    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_FREE =
            SynopNativeLib.downcall("synop_autograd_optimizer_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_LR =
            SynopNativeLib.downcall("synop_autograd_optimizer_lr", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_SET_LR = SynopNativeLib.downcall(
            "synop_autograd_optimizer_set_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_SET_GROUP_LR = SynopNativeLib.downcall(
            "synop_autograd_optimizer_set_group_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT));
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_STEP_COUNT =
            SynopNativeLib.downcall("synop_autograd_optimizer_step_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_STATE_NUMEL =
            SynopNativeLib.downcall("synop_autograd_optimizer_state_numel", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_STEP = SynopNativeLib.downcall(
            "synop_autograd_optimizer_step",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_STEP_VERIFIED = SynopNativeLib.downcall(
            "synop_autograd_optimizer_step_verified",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_STATE_DICT =
            SynopNativeLib.downcall("synop_autograd_optimizer_state_dict", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_OPTIMIZER_LOAD_STATE_DICT =
            SynopNativeLib.downcall("synop_autograd_optimizer_load_state_dict", PTR_OUT_DESC);

    public static final MethodHandle SYNOP_AUTOGRAD_MUON_NEWTON_SCHULZ_5 = SynopNativeLib.downcall(
            "synop_autograd_muon_newton_schulz_5",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_AUTOGRAD_MUON_NEW =
            SynopNativeLib.downcall("synop_autograd_muon_new", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_MUON_FREE =
            SynopNativeLib.downcall("synop_autograd_muon_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_MUON_STEP_COUNT =
            SynopNativeLib.downcall("synop_autograd_muon_step_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_MUON_STEP = SynopNativeLib.downcall(
            "synop_autograd_muon_step",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_AUTOGRAD_LBFGS_NEW =
            SynopNativeLib.downcall("synop_autograd_lbfgs_new", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_LBFGS_FREE =
            SynopNativeLib.downcall("synop_autograd_lbfgs_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_LBFGS_RESET = SynopNativeLib.downcall(
            "synop_autograd_lbfgs_reset",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_LBFGS_STEP_CLOSURE = SynopNativeLib.downcall(
            "synop_autograd_lbfgs_step_closure",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 4. clip_grad_norm_, VerifiedGrads, GradScaler & GradAccumulator (14 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_CLIP_GRAD_NORM = SynopNativeLib.downcall(
            "synop_autograd_clip_grad_norm",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_VERIFY_GRADS = SynopNativeLib.downcall(
            "synop_autograd_verify_grads",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_NEW = SynopNativeLib.downcall(
            "synop_autograd_grad_scaler_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_FREE =
            SynopNativeLib.downcall("synop_autograd_grad_scaler_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_SCALE =
            SynopNativeLib.downcall("synop_autograd_grad_scaler_scale", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_SKIPPED_STEPS =
            SynopNativeLib.downcall("synop_autograd_grad_scaler_skipped_steps", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_SCALE_GRADS_INPLACE = SynopNativeLib.downcall(
            "synop_autograd_grad_scaler_scale_grads_inplace",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_SCALER_STEP_AND_UPDATE = SynopNativeLib.downcall(
            "synop_autograd_grad_scaler_step_and_update",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_NEW = SynopNativeLib.downcall(
            "synop_autograd_grad_accumulator_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_FREE =
            SynopNativeLib.downcall("synop_autograd_grad_accumulator_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_MICRO_STEPS =
            SynopNativeLib.downcall("synop_autograd_grad_accumulator_micro_steps", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_TENSOR_COUNT =
            SynopNativeLib.downcall("synop_autograd_grad_accumulator_tensor_count", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_ADD_MICRO_GRADS = SynopNativeLib.downcall(
            "synop_autograd_grad_accumulator_add_micro_grads",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    public static final MethodHandle SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_FINISH_MEAN = SynopNativeLib.downcall(
            "synop_autograd_grad_accumulator_finish_mean",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Complete 9-Scheduler Suite (12 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_COSINE_WARMUP_LR = SynopNativeLib.downcall(
            "synop_autograd_cosine_warmup_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_STEP_LR = SynopNativeLib.downcall(
            "synop_autograd_step_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_MULTI_STEP_LR = SynopNativeLib.downcall(
            "synop_autograd_multi_step_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_EXPONENTIAL_LR = SynopNativeLib.downcall(
            "synop_autograd_exponential_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_LINEAR_LR = SynopNativeLib.downcall(
            "synop_autograd_linear_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_POLYNOMIAL_LR = SynopNativeLib.downcall(
            "synop_autograd_polynomial_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_ONE_CYCLE_LR = SynopNativeLib.downcall(
            "synop_autograd_one_cycle_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_COSINE_WARM_RESTARTS_LR = SynopNativeLib.downcall(
            "synop_autograd_cosine_warm_restarts_lr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_REDUCE_LR_ON_PLATEAU_NEW = SynopNativeLib.downcall(
            "synop_autograd_reduce_lr_on_plateau_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_REDUCE_LR_ON_PLATEAU_FREE =
            SynopNativeLib.downcall("synop_autograd_reduce_lr_on_plateau_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_REDUCE_LR_ON_PLATEAU_LR =
            SynopNativeLib.downcall("synop_autograd_reduce_lr_on_plateau_lr", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_REDUCE_LR_ON_PLATEAU_STEP_METRIC = SynopNativeLib.downcall(
            "synop_autograd_reduce_lr_on_plateau_step_metric",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Forward-Mode AD (45 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_MAX_DEPTH = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_max_depth",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_CURRENT_LEVEL = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_current_level",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_ENTER = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_enter",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_FREE =
            SynopNativeLib.downcall("synop_autograd_forward_dual_guard_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_LEVEL =
            SynopNativeLib.downcall("synop_autograd_forward_dual_guard_level", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_PARENT_LEVEL =
            SynopNativeLib.downcall("synop_autograd_forward_dual_guard_parent_level", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_NESTING_DEPTH =
            SynopNativeLib.downcall("synop_autograd_forward_dual_guard_nesting_depth", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_MAKE_DUAL = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_make_dual",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_UNPACK_TANGENT = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_unpack_tangent",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_VERIFY_NESTED_ENTER = SynopNativeLib.downcall(
            "synop_autograd_forward_dual_guard_verify_nested_enter",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_CONSTANT =
            SynopNativeLib.downcall("synop_autograd_dual_constant", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_NEW = SynopNativeLib.downcall(
            "synop_autograd_dual_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_FREE =
            SynopNativeLib.downcall("synop_autograd_dual_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_NESTING_ORDER =
            SynopNativeLib.downcall("synop_autograd_dual_nesting_order", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_PRIMAL =
            SynopNativeLib.downcall("synop_autograd_dual_primal", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_TANGENT = SynopNativeLib.downcall(
            "synop_autograd_dual_tangent",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_ADD =
            SynopNativeLib.downcall("synop_autograd_dual_add", DUAL_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SUB =
            SynopNativeLib.downcall("synop_autograd_dual_sub", DUAL_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_MUL =
            SynopNativeLib.downcall("synop_autograd_dual_mul", DUAL_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_DIV =
            SynopNativeLib.downcall("synop_autograd_dual_div", DUAL_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_MATMUL =
            SynopNativeLib.downcall("synop_autograd_dual_matmul", DUAL_BINARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SCALE = SynopNativeLib.downcall(
            "synop_autograd_dual_scale",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_ADD_SCALAR = SynopNativeLib.downcall(
            "synop_autograd_dual_add_scalar",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_RECIP =
            SynopNativeLib.downcall("synop_autograd_dual_recip", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SIN =
            SynopNativeLib.downcall("synop_autograd_dual_sin", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_COS =
            SynopNativeLib.downcall("synop_autograd_dual_cos", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_EXP =
            SynopNativeLib.downcall("synop_autograd_dual_exp", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_LOG =
            SynopNativeLib.downcall("synop_autograd_dual_log", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SQRT =
            SynopNativeLib.downcall("synop_autograd_dual_sqrt", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_TANH =
            SynopNativeLib.downcall("synop_autograd_dual_tanh", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SIGMOID =
            SynopNativeLib.downcall("synop_autograd_dual_sigmoid", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SILU =
            SynopNativeLib.downcall("synop_autograd_dual_silu", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_GELU =
            SynopNativeLib.downcall("synop_autograd_dual_gelu", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_RELU =
            SynopNativeLib.downcall("synop_autograd_dual_relu", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SOFTMAX_LAST =
            SynopNativeLib.downcall("synop_autograd_dual_softmax_last", DUAL_UNARY_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SUM_AXIS = SynopNativeLib.downcall(
            "synop_autograd_dual_sum_axis",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_BOOLEAN, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_RESHAPE = SynopNativeLib.downcall(
            "synop_autograd_dual_reshape",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_TRANSPOSE = SynopNativeLib.downcall(
            "synop_autograd_dual_transpose",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_POW_U32 = SynopNativeLib.downcall(
            "synop_autograd_dual_pow_u32",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_DUAL_SUM_ALL =
            SynopNativeLib.downcall("synop_autograd_dual_sum_all", DUAL_UNARY_DESC);

    public static final MethodHandle SYNOP_AUTOGRAD_JVP = SynopNativeLib.downcall(
            "synop_autograd_jvp",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_KTH_DIRECTIONAL_DERIVATIVE = SynopNativeLib.downcall(
            "synop_autograd_kth_directional_derivative",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_PINN_PDE_DERIVATIVES = SynopNativeLib.downcall(
            "synop_autograd_pinn_pde_derivatives",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_HVP = SynopNativeLib.downcall(
            "synop_autograd_hvp",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_HVP_QUADRATIC = SynopNativeLib.downcall(
            "synop_autograd_hvp_quadratic",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    // =========================================================================
    // 7. Implicit Function Theorem & Neural ODE Adjoint (9 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_IFT_SOLVER_NEW = SynopNativeLib.downcall(
            "synop_autograd_ift_solver_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.JAVA_DOUBLE, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_IFT_SOLVER_FREE =
            SynopNativeLib.downcall("synop_autograd_ift_solver_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_IFT_SOLVE_FIXED_POINT = SynopNativeLib.downcall(
            "synop_autograd_ift_solve_fixed_point",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_IFT_IMPLICIT_VJP_LINEAR = SynopNativeLib.downcall(
            "synop_autograd_ift_implicit_vjp_linear",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_AUTOGRAD_ODE_ADJOINT_NEW = SynopNativeLib.downcall(
            "synop_autograd_ode_adjoint_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_ODE_ADJOINT_FREE =
            SynopNativeLib.downcall("synop_autograd_ode_adjoint_free", VOID_PTR_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ODE_ADJOINT_NUM_STEPS =
            SynopNativeLib.downcall("synop_autograd_ode_adjoint_num_steps", PTR_OUT_DESC);
    public static final MethodHandle SYNOP_AUTOGRAD_ODE_INTEGRATE_RK4 = SynopNativeLib.downcall(
            "synop_autograd_ode_integrate_rk4",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    public static final MethodHandle SYNOP_AUTOGRAD_ODE_BACKWARD_ADJOINT = SynopNativeLib.downcall(
            "synop_autograd_ode_backward_adjoint",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 8. Live 55-Symbol Runtime Capability Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_AUTOGRAD_RUNTIME_CATALOG = SynopNativeLib.downcall(
            "synop_autograd_runtime_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
