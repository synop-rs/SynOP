//! Class 161 — `crates/synop-serve/src/core/sched.rs`:
//! Pure intra-crate leaf of Layer 5 (`synop-serve`):
//! `EngineCoreQueue`, `ContinuousBatchScheduler`, 48B `TokenBudgetPlanner`,
//! DMA-pin-safe `PreemptionCoordinator`, `AdmissionRequest` (P9-R3/R4), and unified `ServeError`.
//!
//! ZERO imports from `162..169`, ZERO L6 (`synop-framework`) imports (INV-5), ZERO external crates.

mod batch;
mod queue;
mod types;

pub use batch::{
    ContinuousBatchScheduler, DecodeStepItem, PrefillChunkItem, RemoteKvAdmitItem, StepSchedulePlan,
};
pub use queue::{
    AdmissionRequest, EngineCoreQueue, PreemptionActionItem, PreemptionCandidate,
    PreemptionCoordinator, TokenBudgetPlanner,
};
pub use types::{
    AsyncWakeHandle, PreemptionPolicy, ReqId, RequestId, SeqExecPhase, SeqId, ServeError,
    ServeResult, WaitOutcome, monotonic_now_ns,
};
