//! Class 169 — `crates/synop-serve/src/exec/gov_and_transport.rs`:
//! Top-level pure Layer 5 Inference Facade (`ServingEngine`), 48B `TenantSlaPolicy` WFQ
//! `AdmissionGovernanceController`, starvation-free `WeightHotSwapCoordinator` (48B
//! `WeightSwapReceipt` embedding 24B `HalEventToken`), dyn-compatible `ServingTransportPort`
//! (`0 E0191`) & 32B LE wire `TokenStreamFrame` (0 HTTP/JSON, 0 L6 imports — INV-5).

mod engine;
mod governance;
mod transport;

pub use engine::ServingEngine;
pub use governance::{AdmissionGovernanceController, WeightHotSwapCoordinator};
pub use transport::{
    InMemoryFrameTransport, ServingTransportPort, TenantSlaPolicy, TokenStreamFrame,
    WeightSwapReceipt,
};
