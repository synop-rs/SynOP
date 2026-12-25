//! Live callback-bridged PyO3 bindings for ALL 20 real Rust RL trainers in `synop_framework::rl`:
//!
//! 1. LLM / Alignment / Reward (6): `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `SftTrainer`, `OpdTrainer`, `RewardTrainer`
//! 2. Control & World Model RL (4): `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`, `DreamerTrainer`
//! 3. Diffusion / Flow / Video RL (5): `FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`
//! 4. Audio LM & Distillation RL (5): `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `DmdTrainer`, `ScmTrainer`
//!
//! Every class instantiates and steps the real Rust trainer struct in `synop_framework::rl` via
//! live Python callback bridges (`Py<PyAny>` invoked under `Python::with_gil`) with zero mocks or stubs.

mod bridges_control;
mod bridges_llm;
mod bridges_world_gen;
mod convert;
mod helpers;
mod trainers_audio_distill;
mod trainers_control;
mod trainers_diffusion;
mod trainers_llm;

use pyo3::prelude::*;

pub use trainers_audio_distill::{
    PyAudioLmDpoTrainer, PyAudioLmGrpoTrainer, PyAudioLmOpdTrainer, PyDmdTrainer, PyScmTrainer,
};
pub use trainers_control::{PyDqnTrainer, PyDreamerTrainer, PyEnvPpoTrainer, PySacTrainer};
pub use trainers_diffusion::{
    PyDiffusionDpoTrainer, PyFlowGrpoTrainer, PyReflTrainer, PySelfForcingVideoTrainer,
    PyVideoGrpoTrainer,
};
pub use trainers_llm::{
    PyDpoTrainer, PyGrpoTrainer, PyOpdTrainer, PyPpoTrainer, PyRewardTrainer, PySftTrainer,
};

// ============================================================================
// Layer-Separated Registration (9 Pure RL + 1 Supervised + 4 Alignment + 6 Distill)
// ============================================================================

pub fn register_pure_rl_trainers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGrpoTrainer>()?;
    m.add_class::<PyPpoTrainer>()?;
    m.add_class::<PyEnvPpoTrainer>()?;
    m.add_class::<PySacTrainer>()?;
    m.add_class::<PyDqnTrainer>()?;
    m.add_class::<PyDreamerTrainer>()?;
    m.add_class::<PyFlowGrpoTrainer>()?;
    m.add_class::<PyVideoGrpoTrainer>()?;
    m.add_class::<PyAudioLmGrpoTrainer>()?;
    Ok(())
}

pub fn register_supervised_trainers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySftTrainer>()?;
    Ok(())
}

pub fn register_alignment_trainers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDpoTrainer>()?;
    m.add_class::<PyRewardTrainer>()?;
    m.add_class::<PyDiffusionDpoTrainer>()?;
    m.add_class::<PyAudioLmDpoTrainer>()?;
    Ok(())
}

pub fn register_distill_trainers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOpdTrainer>()?;
    m.add_class::<PyDmdTrainer>()?;
    m.add_class::<PyScmTrainer>()?;
    m.add_class::<PyAudioLmOpdTrainer>()?;
    m.add_class::<PySelfForcingVideoTrainer>()?;
    m.add_class::<PyReflTrainer>()?;
    Ok(())
}
