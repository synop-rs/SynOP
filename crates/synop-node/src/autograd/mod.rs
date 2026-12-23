//! Layer 3a (`synop-autograd`) Node-API v9 bindings:
//! - Reverse-mode `NativeTape`, `NativeTrackedTensor`, `NativeGradStore`
//! - Complete 12-Optimizer Suite (`NativeAdamW`, `NativeAdam`, `NativeSgd`, `NativeRmsprop`,
//!   `NativeAdagrad`, `NativeAdadelta`, `NativeNAdam`, `NativeRAdam`, `NativeLion`,
//!   `NativeAdafactor`, `NativeMuon` + `autograd_muon_newton_schulz_5`, `NativeLbfgs`)
//! - `NativeParamGroup`, `NativeOptimizerStateDict`, `NativeGradScaler`, `NativeGradAccumulator`,
//!   `autograd_clip_grad_norm`
//! - Complete 9-Scheduler Suite (both functional helpers and classes: `NativeCosineWarmupScheduler`,
//!   `NativeStepLR`, `NativeMultiStepLR`, `NativeExponentialLR`, `NativeLinearLR`,
//!   `NativePolynomialLR`, `NativeOneCycleLR`, `NativeCosineAnnealingWarmRestarts`,
//!   `NativeReduceLrOnPlateau`, `NativeReduceLROnPlateau`)
//! - Forward-mode AD (`NativeDualTensor`, `NativeForwardDualGuard`, `autograd_jvp`,
//!   `autograd_kth_directional_derivative`, `autograd_pinn_pde_derivatives`, `autograd_hvp`,
//!   `autograd_hvp_quadratic`)
//! - Implicit / Scientific AD (`NativeImplicitIftSolver`, `NativeNeuralOdeAdjoint`)
//! - Runtime capability catalog (`autograd_runtime_catalog`)

mod common;
mod tape;
mod optimizers_state;
mod optimizers_advanced;
mod grad_schedulers;
mod forward_ad;
mod implicit_catalog;
mod math_engines;

pub use common::{NativeTrackedTensor, NativeGradStore, TapeLossNode, NativeLifStepResult};
pub use tape::{NativeTape};
pub use optimizers_state::{
    NativeParamGroup, OptimizerStateTensorEntry, NativeOptimizerStateDict, NativeAdamW,
    NativeAdam, NativeSgd, NativeRmsprop, NativeAdagrad, NativeAdadelta,
};
pub use optimizers_advanced::{
    NativeNAdam, NativeRAdam, NativeLion, NativeAdafactor, autograd_muon_newton_schulz_5,
    NativeMuon, LbfgsEvalResult, LbfgsStepResult, NativeLbfgs,
};
pub use grad_schedulers::{
    NativeClipGradNormResult, autograd_clip_grad_norm, NativeGradScaler,
    NativeGradScalerStepResult, NativeGradAccumulator, autograd_cosine_warmup_lr,
    autograd_step_lr, autograd_multi_step_lr, autograd_exponential_lr, autograd_linear_lr,
    autograd_polynomial_lr, autograd_one_cycle_lr, autograd_cosine_warm_restarts_lr,
    NativeReduceLrOnPlateau, NativeCosineWarmupScheduler, NativeStepLR, NativeMultiStepLR,
    NativeExponentialLR, NativeLinearLR, NativePolynomialLR, NativeOneCycleLR,
    NativeCosineAnnealingWarmRestarts, NativeReduceLROnPlateau,
};
pub use forward_ad::{
    NativeDualTensor, NativeForwardDualGuard, NativeJvpResult, autograd_jvp,
    autograd_kth_directional_derivative, NativePinnDerivatives, autograd_pinn_pde_derivatives,
    autograd_hvp, autograd_hvp_quadratic,
};
pub use implicit_catalog::{
    NativeFixedPointResult, NativeImplicitVjpResult, NativeImplicitIftSolver,
    NativeOdeAdjointResult, NativeNeuralOdeAdjoint, AutogradRuntimeCatalog,
    autograd_clip_and_verify_grads, autograd_runtime_catalog,
};
pub use math_engines::{
    QuadraturePoint, algebra_prime_field_inv, algebra_prime_field_mul, algebra_se3_act,
    algebra_so3_exp_map, algebra_so3_fold_chain, algebra_so3_log_map, analysis_birkhoff_project,
    analysis_birkhoff_riemannian_step, analysis_quadrature_nodes_weights, analysis_simplex_project,
    analysis_sphere_riemannian_step, analysis_vector_norm, geometry_metric_lower_index,
    geometry_metric_raise_index, geometry_wedge_product,
};
