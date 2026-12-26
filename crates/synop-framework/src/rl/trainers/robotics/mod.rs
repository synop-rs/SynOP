//! Robotics & Vision-Language-Action (VLA) RL trainers:
//! `RoboticsChunkPpoTrainer`, `ReinFlowTrainer`, and `FlowQlearningTrainer` (FQL).

pub mod chunk_ppo;
pub mod flow_qlearning;
pub mod reinflow;

pub use chunk_ppo::{clamp_action_chunk_safe, RoboticsChunkPpoConfig, RoboticsChunkPpoTrainer};
pub use flow_qlearning::{
    flow_bc_interpolant, fql_step, FlowQlearningConfig, FlowQlearningTrainer, FqlBatchReport,
    FqlStepInput, FqlStepOutput,
};
pub use reinflow::{
    reinflow_gaussian_log_prob, reinflow_step_loss, ReinFlowConfig, ReinFlowGroupReport,
    ReinFlowStepOutput, ReinFlowTrainer, ReinFlowTrajectoryInput,
};
