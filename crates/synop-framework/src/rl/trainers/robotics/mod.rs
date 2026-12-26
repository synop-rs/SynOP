//! Robotics & Vision-Language-Action (VLA) Action-Chunk RL trainers (`RoboticsChunkPpoTrainer`).

pub mod chunk_ppo;

pub use chunk_ppo::{clamp_action_chunk_safe, RoboticsChunkPpoConfig, RoboticsChunkPpoTrainer};
