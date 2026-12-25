//! # `synop-math` (Layer 3: Mathematical Computing & Optimization Layer)
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, zero external math crates) mathematical core:
//! - 5 orthogonal mathematical branches: `algebra`, `geometry`, `analysis`, `probability`, `optim`
//! - Canonical trait hierarchy (`math_hierarchy`: `MathSpace`, `MathEngine`, `MathBridge`)
//! - Tensor-level mathematical domain control (`math_domain`: `MathTensor`, `AnalyticScope`, `MathDomainController`)
//! - Reverse-mode `Tape`, forward-mode `DualTensor`, `Differential`, 10-Optimizer Fused Suite, and 9 LR Schedulers.

#![forbid(unsafe_code)]

pub mod algebra;
pub mod algebra_engine;
pub mod analysis;
pub mod calculus;
pub mod calculus_op;
pub mod differential;
pub mod engine;
pub mod forward_dual;
pub mod geometry;
pub mod implicit;
pub mod math_domain;
pub mod math_hierarchy;
pub mod optim;
pub mod probability;
pub mod scheduler;
pub mod tape;

pub use algebra::{
    ModRing, PrimeField, QrDecomp, SE3, SO3, SymmetricEigen, chinese_remainder_theorem,
    cholesky_decomp, householder_qr, jacobi_symmetric_eigen, lu_solve_and_det,
};
pub use algebra_engine::{AlgebraEngine, CompositionReport, EquivarianceReport, MorphismSpec};
pub use analysis::{
    Domain, Manifold, Measure, NormKind, SpaceSpec, adaptive_simpson_1d, bisection_1d,
    cosine_similarity_f64, curl_3d, gradient_fd, hessian_fd, inner_product_f64, jacobian_fd,
    log_sigmoid_f64, logsumexp_f32, lp_norm, secant_1d, sigmoid_f32, sigmoid_f64,
    softmax_slice_f32, softplus_f32, softplus_f64, symexp, symlog, vector_distance, vector_norm,
};
pub use calculus::{QuadratureRule, quadrature_nodes_weights};
pub use calculus_op::{
    CalculusMeta, CalculusNodeInfo, CalculusOpKind, CalculusPolicy, DifferentialTransform,
    TapeIntegrandFn,
};
pub use differential::Differential;
pub use geometry::{
    IndexVariance, MetricTensor, PoincareBall, StiefelManifold, christoffel_symbols,
    hodge_dual_3d, interior_product, ricci_and_scalar_curvature, riemann_curvature_tensor,
    sectional_curvature, two_form_norm, wedge_product,
};
pub use engine::{
    AnalysisEngine, CalculusEngine, ClipPolicy, GradEngine, GradHook, GradMap, GradMode,
    GradPolicy, NonFinitePolicy, ParamId, StepOutcome,
};

pub use forward_dual::{
    jvp, kth_directional_derivative, DiffLevelId, DualTensor, ForwardDualGuard, HvpLinearOperator,
};
pub use implicit::{pinn_pde_derivatives, ImplicitIftSolver, NeuralOdeAdjoint};
pub use math_domain::{
    AnalyticScope, DomainAuditEntry, DomainAuditReport, MathDomainController, MathTensor,
};
pub use math_hierarchy::{
    AlgebraicSpace, FourierBridge, GeometryEngine, KernelLiftBridge, MathBranch, MathBridge,
    MathEngine, MathSpace, MeasureSpace, MetricSpace, OptimizationEngine, ProbabilitySpace,
    RiemannianSpace, So3ExpBridge,
};
pub use probability::{
    Categorical, Dirichlet, Normal, ProbabilityEngine, cross_entropy, digamma, erf_f64,
    js_divergence, kl_divergence, ln_gamma, mutual_information_2d, shannon_entropy,
    wasserstein_1d,
};
pub use optim::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig,
    AdamW, AdamWConfig, AsyncGradOffloader, GradAccumulator, GradScaler, Lbfgs, LbfgsConfig, Lion,
    LionConfig, Muon, MuonConfig, NAdam, NAdamConfig, OffloadAdamWConfig, OffloadOptimizerKind,
    OffloadStepStats, Optimizer, OptimizerStateDict, ParamGroup, RAdam, RAdamConfig, Rmsprop,
    RmspropConfig, Sam, SamConfig, Sgd, SgdConfig, VerifiedGrads, clip_grad_norm_,
    muon_newton_schulz_5,
};
pub use scheduler::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR, LinearLR, LrScheduler,
    MultiStepLR, OneCycleLR, PolynomialLR, ReduceLROnPlateau, StepLR,
};
pub use tape::{BoundaryVjpFn, GradStore, NodeId, Tape, TrackedTensor};
