//! Policy & Generative Distillation Trainers: OPD / GKD, DMD / DMD2, and sCM.

pub mod dmd;
pub mod opd;
pub mod scm;

pub use dmd::{DmdBatchItem, DmdConfig, DmdTrainer};
pub use opd::{OpdConfig, OpdTrainer};
pub use scm::{ScmBatchItem, ScmConfig, ScmTrainer};
