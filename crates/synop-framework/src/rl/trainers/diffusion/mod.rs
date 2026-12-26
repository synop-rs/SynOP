//! Pure RL Diffusion / Flow trainer (`FlowGrpoTrainer`) and GRPO-Guard variance regulation.

pub mod flow_grpo;

pub use flow_grpo::{
    grpo_guard_regulated_ratio, FlowGrpoConfig, FlowGrpoTrainer, GrpoGuardConfig,
    GrpoGuardRatioOutput,
};
