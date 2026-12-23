//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3a Autograd
//! (`synop-math`, 55/55 `pub use` parity).
//!
//! Exposes reverse-mode autodiff (`Tape`, `TrackedTensor`, `GradStore`, `NodeId`),
//! all 12 optimizers (`AdamW`, `Adam`, `Sgd`, `Rmsprop`, `Adagrad`, `Adadelta`, `NAdam`,
//! `RAdam`, `Lion`, `Adafactor`, `Muon` + `muon_newton_schulz_5`, `Lbfgs`), `ParamGroup`,
//! `OptimizerStateDict`, `VerifiedGrads`, `GradScaler`, `GradAccumulator`, `clip_grad_norm_`,
//! all 9 LR schedulers (`LrScheduler` suite + `ReduceLROnPlateau`), forward-mode AD
//! (`DiffLevelId`, `ForwardDualGuard`, `DualTensor`, `jvp`, `kth_directional_derivative`,
//! `HvpLinearOperator`), and implicit/scientific AD (`pinn_pde_derivatives`,
//! `ImplicitIftSolver`, `NeuralOdeAdjoint`) behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs,
//! and 8-byte opaque RAII handles.


mod types;
mod tape_core;
mod tape_ops;
mod params_state;
mod optimizers;
mod grad_schedulers;
mod forward_ad;
mod ift_ode_catalog;
mod math_engines;

pub use types::{
    SynopAdadeltaConfig, SynopAdafactorConfig, SynopAdagradConfig, SynopAdamConfig,
    SynopAdamWConfig, SynopAutogradRuntimeCatalog, SynopDualFn, SynopDualTensorHandle,
    SynopFixedPointInfo, SynopForwardDualGuardHandle, SynopGradAccumulatorHandle,
    SynopGradScalerHandle, SynopGradStoreHandle, SynopImplicitIftSolverHandle,
    SynopImplicitVjpInfo, SynopLbfgsConfig, SynopLbfgsEvalFn, SynopLbfgsHandle,
    SynopLbfgsStepResult, SynopLionConfig, SynopMuonConfig, SynopMuonHandle, SynopNAdamConfig,
    SynopNeuralOdeAdjointHandle, SynopOdeDynamicsFn, SynopOdeVjpFn, SynopOptimizerHandle,
    SynopOptimizerStateDictHandle, SynopParamGroupHandle, SynopRAdamConfig,
    SynopReduceLrOnPlateauHandle, SynopRmspropConfig, SynopSgdConfig, SynopTapeHandle,
    SynopTapeLossNode, SynopTensorUnaryFn, SynopTrackedTensorHandle,
};

pub use tape_core::{
    synop_math_grad_store_free, synop_math_grad_store_get,
    synop_math_grad_store_get_by_id, synop_math_tape_abs, synop_math_tape_add,
    synop_math_tape_add_bias, synop_math_tape_cat, synop_math_tape_conv1d,
    synop_math_tape_cos, synop_math_tape_div, synop_math_tape_exp,
    synop_math_tape_free, synop_math_tape_gelu, synop_math_tape_groupnorm,
    synop_math_tape_layernorm, synop_math_tape_leaf, synop_math_tape_log,
    synop_math_tape_log_softmax, synop_math_tape_matmul, synop_math_tape_mean_dim,
    synop_math_tape_mul, synop_math_tape_neg, synop_math_tape_new,
    synop_math_tape_permute, synop_math_tape_relu, synop_math_tape_reshape,
    synop_math_tape_rmsnorm, synop_math_tape_scale, synop_math_tape_sdpa,
    synop_math_tape_sigmoid, synop_math_tape_silu, synop_math_tape_sin,
    synop_math_tape_softmax, synop_math_tape_sqrt, synop_math_tape_stack,
    synop_math_tape_sub, synop_math_tape_sum_dim, synop_math_tape_swiglu,
    synop_math_tape_tanh, synop_math_tracked_free, synop_math_tracked_id,
    synop_math_tracked_requires_grad, synop_math_tracked_tensor,
};

pub use tape_ops::{
    synop_math_tape_adaptive_avg_pool2d, synop_math_tape_avg_pool2d,
    synop_math_tape_backward, synop_math_tape_backward_from_loss,
    synop_math_tape_bce_with_logits_loss, synop_math_tape_clamp,
    synop_math_tape_conv2d, synop_math_tape_cross_entropy_loss,
    synop_math_tape_dropout, synop_math_tape_huber_loss,
    synop_math_tape_kl_div_loss, synop_math_tape_l1_loss, synop_math_tape_lif_step,
    synop_math_tape_max_pool2d, synop_math_tape_mse_loss, synop_math_tape_nll_loss,
    synop_math_tape_pow_scalar, synop_math_tape_smooth_l1_loss,
    synop_math_tape_ssm_scan,
};

pub use params_state::{
    synop_math_param_group_free, synop_math_param_group_indices,
    synop_math_param_group_lr, synop_math_param_group_new,
    synop_math_param_group_weight_decay, synop_math_state_dict_free,
    synop_math_state_dict_get_tensor, synop_math_state_dict_insert_tensor,
    synop_math_state_dict_new, synop_math_state_dict_optimizer_type,
    synop_math_state_dict_step_count, synop_math_state_dict_tensor_count,
    synop_math_state_dict_tensor_key_at,
};

pub use optimizers::{
    synop_math_adadelta_new, synop_math_adafactor_new, synop_math_adagrad_new,
    synop_math_adam_new, synop_math_adamw_new, synop_math_adamw_with_param_groups,
    synop_math_lbfgs_free, synop_math_lbfgs_new, synop_math_lbfgs_reset,
    synop_math_lbfgs_step_closure, synop_math_lion_new, synop_math_muon_free,
    synop_math_muon_new, synop_math_muon_newton_schulz_5, synop_math_muon_step,
    synop_math_muon_step_count, synop_math_nadam_new, synop_math_optimizer_free,
    synop_math_optimizer_load_state_dict, synop_math_optimizer_lr,
    synop_math_optimizer_set_group_lr, synop_math_optimizer_set_lr,
    synop_math_optimizer_state_dict, synop_math_optimizer_state_numel,
    synop_math_optimizer_step, synop_math_optimizer_step_count,
    synop_math_optimizer_step_verified, synop_math_radam_new,
    synop_math_rmsprop_new, synop_math_sgd_new,
};

pub use grad_schedulers::{
    synop_math_clip_grad_norm, synop_math_cosine_warm_restarts_lr,
    synop_math_cosine_warmup_lr, synop_math_exponential_lr,
    synop_math_grad_accumulator_add_micro_grads,
    synop_math_grad_accumulator_finish_mean, synop_math_grad_accumulator_free,
    synop_math_grad_accumulator_micro_steps, synop_math_grad_accumulator_new,
    synop_math_grad_accumulator_tensor_count, synop_math_grad_scaler_free,
    synop_math_grad_scaler_new, synop_math_grad_scaler_scale,
    synop_math_grad_scaler_scale_grads_inplace, synop_math_grad_scaler_skipped_steps,
    synop_math_grad_scaler_step_and_update, synop_math_linear_lr,
    synop_math_multi_step_lr, synop_math_one_cycle_lr, synop_math_polynomial_lr,
    synop_math_reduce_lr_on_plateau_free, synop_math_reduce_lr_on_plateau_lr,
    synop_math_reduce_lr_on_plateau_new, synop_math_reduce_lr_on_plateau_step_metric,
    synop_math_step_lr, synop_math_verify_grads,
};

pub use forward_ad::{
    synop_math_dual_add, synop_math_dual_add_scalar, synop_math_dual_constant,
    synop_math_dual_cos, synop_math_dual_div, synop_math_dual_exp,
    synop_math_dual_free, synop_math_dual_gelu, synop_math_dual_log,
    synop_math_dual_matmul, synop_math_dual_mul, synop_math_dual_nesting_order,
    synop_math_dual_new, synop_math_dual_pow_u32, synop_math_dual_primal,
    synop_math_dual_recip, synop_math_dual_relu, synop_math_dual_reshape,
    synop_math_dual_scale, synop_math_dual_sigmoid, synop_math_dual_silu,
    synop_math_dual_sin, synop_math_dual_softmax_last, synop_math_dual_sqrt,
    synop_math_dual_sub, synop_math_dual_sum_all, synop_math_dual_sum_axis,
    synop_math_dual_tangent, synop_math_dual_tanh, synop_math_dual_transpose,
    synop_math_forward_dual_guard_current_level, synop_math_forward_dual_guard_enter,
    synop_math_forward_dual_guard_free, synop_math_forward_dual_guard_level,
    synop_math_forward_dual_guard_make_dual, synop_math_forward_dual_guard_max_depth,
    synop_math_forward_dual_guard_nesting_depth,
    synop_math_forward_dual_guard_parent_level,
    synop_math_forward_dual_guard_unpack_tangent,
    synop_math_forward_dual_guard_verify_nested_enter, synop_math_hvp,
    synop_math_hvp_quadratic, synop_math_jvp, synop_math_kth_directional_derivative,
    synop_math_pinn_pde_derivatives,
};

pub use ift_ode_catalog::{
    synop_math_ift_implicit_vjp_linear, synop_math_ift_solve_fixed_point,
    synop_math_ift_solver_free, synop_math_ift_solver_new,
    synop_math_ode_adjoint_free, synop_math_ode_adjoint_new,
    synop_math_ode_adjoint_num_steps, synop_math_ode_backward_adjoint,
    synop_math_ode_integrate_rk4, synop_math_runtime_catalog,
};

pub use math_engines::{
    synop_algebra_prime_field_inv, synop_algebra_prime_field_mul, synop_algebra_se3_act,
    synop_algebra_so3_act, synop_algebra_so3_compose, synop_algebra_so3_exp_map,
    synop_algebra_so3_log_map, synop_analysis_birkhoff_project,
    synop_analysis_birkhoff_riemannian_step, synop_analysis_quadrature_nodes_weights,
    synop_analysis_simplex_project, synop_analysis_sphere_riemannian_step,
    synop_analysis_vector_norm, synop_geometry_metric_det, synop_geometry_metric_lower_index,
    synop_geometry_metric_raise_index, synop_geometry_wedge_product,
};
