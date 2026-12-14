//! General On-Policy & Off-Policy Control / Robotics RL trainers.

pub mod dqn;
pub mod env_ppo;
pub mod sac;

pub use dqn::{DqnAgentBackend, DqnConfig, DqnTrainer};
pub use env_ppo::{
    ActorCriticAction, ActorCriticEval, ControlActorCritic, EnvPpoConfig, EnvPpoTrainer,
};
pub use sac::{SacActorSample, SacAgentBackend, SacConfig, SacTrainer};
