//! # `synop-autograd`
//!
//! SynOP v1.3 L3 Reverse-Mode Autodiff Tape, Complete 10-Optimizer Fused Suite
//! (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`),
//! `ParamGroup`, `OptimizerStateDict`, `GradScaler`, 9 LR Schedulers, `clip_grad_norm_`,
//! and `GradAccumulator` (zero external crates).

pub mod forward_dual;
pub mod implicit;
pub mod optim;
pub mod scheduler;
pub mod tape;

pub use forward_dual::{
    jvp, kth_directional_derivative, DiffLevelId, DualTensor, ForwardDualGuard, HvpLinearOperator,
};
pub use implicit::{pinn_pde_derivatives, ImplicitIftSolver, NeuralOdeAdjoint};
pub use optim::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig,
    AdamW, AdamWConfig, GradAccumulator, GradScaler, Lion, LionConfig, NAdam, NAdamConfig,
    Optimizer, OptimizerStateDict, ParamGroup, RAdam, RAdamConfig, Rmsprop, RmspropConfig, Sgd,
    SgdConfig, clip_grad_norm_,
};
pub use scheduler::{
    CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR, LinearLR, LrScheduler,
    MultiStepLR, OneCycleLR, PolynomialLR, ReduceLROnPlateau, StepLR,
};
pub use tape::{GradStore, NodeId, Tape, TrackedTensor};
