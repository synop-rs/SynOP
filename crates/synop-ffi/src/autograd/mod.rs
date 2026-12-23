//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3a Autograd
//! (`synop-autograd`, 55/55 `pub use` parity).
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
    synop_autograd_grad_store_free, synop_autograd_grad_store_get,
    synop_autograd_grad_store_get_by_id, synop_autograd_tape_abs, synop_autograd_tape_add,
    synop_autograd_tape_add_bias, synop_autograd_tape_cat, synop_autograd_tape_conv1d,
    synop_autograd_tape_cos, synop_autograd_tape_div, synop_autograd_tape_exp,
    synop_autograd_tape_free, synop_autograd_tape_gelu, synop_autograd_tape_groupnorm,
    synop_autograd_tape_layernorm, synop_autograd_tape_leaf, synop_autograd_tape_log,
    synop_autograd_tape_log_softmax, synop_autograd_tape_matmul, synop_autograd_tape_mean_dim,
    synop_autograd_tape_mul, synop_autograd_tape_neg, synop_autograd_tape_new,
    synop_autograd_tape_permute, synop_autograd_tape_relu, synop_autograd_tape_reshape,
    synop_autograd_tape_rmsnorm, synop_autograd_tape_scale, synop_autograd_tape_sdpa,
    synop_autograd_tape_sigmoid, synop_autograd_tape_silu, synop_autograd_tape_sin,
    synop_autograd_tape_softmax, synop_autograd_tape_sqrt, synop_autograd_tape_stack,
    synop_autograd_tape_sub, synop_autograd_tape_sum_dim, synop_autograd_tape_swiglu,
    synop_autograd_tape_tanh, synop_autograd_tracked_free, synop_autograd_tracked_id,
    synop_autograd_tracked_requires_grad, synop_autograd_tracked_tensor,
};

pub use tape_ops::{
    synop_autograd_tape_adaptive_avg_pool2d, synop_autograd_tape_avg_pool2d,
    synop_autograd_tape_backward, synop_autograd_tape_backward_from_loss,
    synop_autograd_tape_bce_with_logits_loss, synop_autograd_tape_clamp,
    synop_autograd_tape_conv2d, synop_autograd_tape_cross_entropy_loss,
    synop_autograd_tape_dropout, synop_autograd_tape_huber_loss,
    synop_autograd_tape_kl_div_loss, synop_autograd_tape_l1_loss, synop_autograd_tape_lif_step,
    synop_autograd_tape_max_pool2d, synop_autograd_tape_mse_loss, synop_autograd_tape_nll_loss,
    synop_autograd_tape_pow_scalar, synop_autograd_tape_smooth_l1_loss,
    synop_autograd_tape_ssm_scan,
};

pub use params_state::{
    synop_autograd_param_group_free, synop_autograd_param_group_indices,
    synop_autograd_param_group_lr, synop_autograd_param_group_new,
    synop_autograd_param_group_weight_decay, synop_autograd_state_dict_free,
    synop_autograd_state_dict_get_tensor, synop_autograd_state_dict_insert_tensor,
    synop_autograd_state_dict_new, synop_autograd_state_dict_optimizer_type,
    synop_autograd_state_dict_step_count, synop_autograd_state_dict_tensor_count,
    synop_autograd_state_dict_tensor_key_at,
};

pub use optimizers::{
    synop_autograd_adadelta_new, synop_autograd_adafactor_new, synop_autograd_adagrad_new,
    synop_autograd_adam_new, synop_autograd_adamw_new, synop_autograd_adamw_with_param_groups,
    synop_autograd_lbfgs_free, synop_autograd_lbfgs_new, synop_autograd_lbfgs_reset,
    synop_autograd_lbfgs_step_closure, synop_autograd_lion_new, synop_autograd_muon_free,
    synop_autograd_muon_new, synop_autograd_muon_newton_schulz_5, synop_autograd_muon_step,
    synop_autograd_muon_step_count, synop_autograd_nadam_new, synop_autograd_optimizer_free,
    synop_autograd_optimizer_load_state_dict, synop_autograd_optimizer_lr,
    synop_autograd_optimizer_set_group_lr, synop_autograd_optimizer_set_lr,
    synop_autograd_optimizer_state_dict, synop_autograd_optimizer_state_numel,
    synop_autograd_optimizer_step, synop_autograd_optimizer_step_count,
    synop_autograd_optimizer_step_verified, synop_autograd_radam_new,
    synop_autograd_rmsprop_new, synop_autograd_sgd_new,
};

pub use grad_schedulers::{
    synop_autograd_clip_grad_norm, synop_autograd_cosine_warm_restarts_lr,
    synop_autograd_cosine_warmup_lr, synop_autograd_exponential_lr,
    synop_autograd_grad_accumulator_add_micro_grads,
    synop_autograd_grad_accumulator_finish_mean, synop_autograd_grad_accumulator_free,
    synop_autograd_grad_accumulator_micro_steps, synop_autograd_grad_accumulator_new,
    synop_autograd_grad_accumulator_tensor_count, synop_autograd_grad_scaler_free,
    synop_autograd_grad_scaler_new, synop_autograd_grad_scaler_scale,
    synop_autograd_grad_scaler_scale_grads_inplace, synop_autograd_grad_scaler_skipped_steps,
    synop_autograd_grad_scaler_step_and_update, synop_autograd_linear_lr,
    synop_autograd_multi_step_lr, synop_autograd_one_cycle_lr, synop_autograd_polynomial_lr,
    synop_autograd_reduce_lr_on_plateau_free, synop_autograd_reduce_lr_on_plateau_lr,
    synop_autograd_reduce_lr_on_plateau_new, synop_autograd_reduce_lr_on_plateau_step_metric,
    synop_autograd_step_lr, synop_autograd_verify_grads,
};

pub use forward_ad::{
    synop_autograd_dual_add, synop_autograd_dual_add_scalar, synop_autograd_dual_constant,
    synop_autograd_dual_cos, synop_autograd_dual_div, synop_autograd_dual_exp,
    synop_autograd_dual_free, synop_autograd_dual_gelu, synop_autograd_dual_log,
    synop_autograd_dual_matmul, synop_autograd_dual_mul, synop_autograd_dual_nesting_order,
    synop_autograd_dual_new, synop_autograd_dual_pow_u32, synop_autograd_dual_primal,
    synop_autograd_dual_recip, synop_autograd_dual_relu, synop_autograd_dual_reshape,
    synop_autograd_dual_scale, synop_autograd_dual_sigmoid, synop_autograd_dual_silu,
    synop_autograd_dual_sin, synop_autograd_dual_softmax_last, synop_autograd_dual_sqrt,
    synop_autograd_dual_sub, synop_autograd_dual_sum_all, synop_autograd_dual_sum_axis,
    synop_autograd_dual_tangent, synop_autograd_dual_tanh, synop_autograd_dual_transpose,
    synop_autograd_forward_dual_guard_current_level, synop_autograd_forward_dual_guard_enter,
    synop_autograd_forward_dual_guard_free, synop_autograd_forward_dual_guard_level,
    synop_autograd_forward_dual_guard_make_dual, synop_autograd_forward_dual_guard_max_depth,
    synop_autograd_forward_dual_guard_nesting_depth,
    synop_autograd_forward_dual_guard_parent_level,
    synop_autograd_forward_dual_guard_unpack_tangent,
    synop_autograd_forward_dual_guard_verify_nested_enter, synop_autograd_hvp,
    synop_autograd_hvp_quadratic, synop_autograd_jvp, synop_autograd_kth_directional_derivative,
    synop_autograd_pinn_pde_derivatives,
};

pub use ift_ode_catalog::{
    synop_autograd_ift_implicit_vjp_linear, synop_autograd_ift_solve_fixed_point,
    synop_autograd_ift_solver_free, synop_autograd_ift_solver_new,
    synop_autograd_ode_adjoint_free, synop_autograd_ode_adjoint_new,
    synop_autograd_ode_adjoint_num_steps, synop_autograd_ode_backward_adjoint,
    synop_autograd_ode_integrate_rk4, synop_autograd_runtime_catalog,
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
