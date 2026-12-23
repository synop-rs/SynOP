//! # `synop-autograd`
//!
//! SynOP v1.3 L3 Reverse-Mode Autodiff Tape, Complete 10-Optimizer Fused Suite
//! (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`),
//! `ParamGroup`, `OptimizerStateDict`, `GradScaler`, 9 LR Schedulers, `clip_grad_norm_`,
//! and `GradAccumulator` (zero external crates).

#![forbid(unsafe_code)]

pub mod algebra;
pub mod algebra_engine;
pub mod analysis;
pub mod calculus;
pub mod differential;
pub mod engine;
pub mod forward_dual;
pub mod geometry;
pub mod implicit;
pub mod optim;
pub mod scheduler;
pub mod tape;

pub use algebra::{ModRing, PrimeField, SE3, SO3};
pub use algebra_engine::{AlgebraEngine, CompositionReport, EquivarianceReport, MorphismSpec};
pub use analysis::{Domain, Manifold, Measure, NormKind, SpaceSpec, vector_distance, vector_norm};
pub use calculus::{QuadratureRule, quadrature_nodes_weights};
pub use differential::Differential;
pub use geometry::{
    IndexVariance, MetricTensor, christoffel_symbols, ricci_and_scalar_curvature, wedge_product,
};
pub use engine::{
    AnalysisEngine, CalculusEngine, ClipPolicy, GradEngine, GradHook, GradMap, GradMode,
    GradPolicy, NonFinitePolicy, ParamId, StepOutcome,
};

pub use forward_dual::{
    jvp, kth_directional_derivative, DiffLevelId, DualTensor, ForwardDualGuard, HvpLinearOperator,
};
pub use implicit::{pinn_pde_derivatives, ImplicitIftSolver, NeuralOdeAdjoint};
pub use optim::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig,
    AdamW, AdamWConfig, GradAccumulator, GradScaler, Lbfgs, LbfgsConfig, Lion, LionConfig, Muon,
    MuonConfig, NAdam, NAdamConfig, Optimizer, OptimizerStateDict, ParamGroup, RAdam, RAdamConfig,
    Rmsprop, RmspropConfig, Sgd, SgdConfig, VerifiedGrads, clip_grad_norm_, muon_newton_schulz_5,
};
pub use scheduler::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR, LinearLR, LrScheduler,
    MultiStepLR, OneCycleLR, PolynomialLR, ReduceLROnPlateau, StepLR,
};
pub use tape::{BoundaryVjpFn, GradStore, NodeId, Tape, TrackedTensor};
