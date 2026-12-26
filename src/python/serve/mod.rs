//! Layer 5 (`synop-serve`) PyO3 bindings exposed as `synop._core.serve`:
//! - Batch-invariant stateless Philox sampler (`SamplingParams`, `StatelessTokenSampler`, `StopCriteriaEvaluator`)
//! - Paged KV-cache pool & 4-tuple isolated `PrefixRadixCache` (`KvBlockQuantDesc`, `PagedKvPool`, `PrefixRadixCache`)
//! - Lock-free 256-bucket HDR latency histogram (`LockFreeHdrHistogram`) & `TokenBudgetPlanner`

mod composable_kv;
mod decision;
mod engine_catalog;
mod kv_scheduler;
mod sampling_cache;
mod state_disagg;
mod subcubic_kv;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_model::ModalityHash;
use synop_serve::{
    MSA2_OFFLOAD_BLOCK_TOKENS, MSA2_OFFLOAD_HEAD_DIM, MSA2_OFFLOAD_PAGE_BYTES, ServeError,
    StopReason,
};

use engine_catalog::serve_enum_catalog;
use kv_scheduler::monotonic_now_ns;
use sampling_cache::apply_no_repeat_ngram;

pub use engine_catalog::{
    PyBoundedTelemetryRing, PyDisaggregatedKvTransferPort, PyFrontierSpeculativeBridge,
    PyPipelineRegistry, PyServingEngine,
};
pub use composable_kv::PyComposableKvCache;
pub use kv_scheduler::{
    PyAdmissionGovernanceController, PyContinuousBatchScheduler, PyDecodeGraphBucketRunner,
    PyGrammarBitmaskFsm, PyKvCacheManager, PyOffloadedSparseKvPrefetcher,
};
pub use sampling_cache::{
    PyByteVocabDetokenizer, PyKvBlockQuantDesc, PyLockFreeHdrHistogram, PyLogitProcessorChain,
    PyPagedKvPool, PyPrefixRadixCache, PySamplingParams, PyStatelessTokenSampler,
    PyStopCriteriaEvaluator, PyTokenBudgetPlanner,
};
pub use state_disagg::{
    PyDisaggConfig, PyInMemoryFrameTransport, PyInProcessKvTransferBackend,
    PyLiveTelemetrySidecar, PyMultiLoraBatchDispatcher, PyOnlineSequenceStateTable,
    PyOnlineSubgraphRecSysHook, PyPagedStatePool, PyPreemptionCoordinator,
    PySpeculativeDecodeCoordinator, PyStateSlotHandle, PyWeightHotSwapCoordinator,
};

fn serve_err(e: ServeError) -> PyErr {
    match e {
        ServeError::InvalidConfig { .. }
        | ServeError::InvalidSamplingParams(_)
        | ServeError::InvalidKvQuantSpec(_)
        | ServeError::PrefixIsolationMismatch(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn stop_reason_name(r: StopReason) -> &'static str {
    match r {
        StopReason::NotStopped => "not_stopped",
        StopReason::EosToken => "eos_token",
        StopReason::StopSequenceMatched => "stop_sequence_matched",
        StopReason::MaxNewTokensReached => "max_new_tokens_reached",
        StopReason::GrammarAcceptedAndClosed => "grammar_accepted_and_closed",
        StopReason::Cancelled => "cancelled",
        StopReason::PeerAborted => "peer_aborted",
    }
}

fn parse_mm_hash(raw: Option<&[u8]>) -> PyResult<ModalityHash> {
    let Some(bytes) = raw else {
        return Ok(ModalityHash::NONE);
    };
    if bytes.len() != 32 {
        return Err(PyValueError::new_err(
            "mm_hash must be exactly 32 bytes (BLAKE2b-256 digest)",
        ));
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(bytes);
    Ok(ModalityHash { digest })
}

pub fn register_serve_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "serve")?;
    m.add("MSA2_OFFLOAD_BLOCK_TOKENS", MSA2_OFFLOAD_BLOCK_TOKENS)?;
    m.add("MSA2_OFFLOAD_HEAD_DIM", MSA2_OFFLOAD_HEAD_DIM)?;
    m.add("MSA2_OFFLOAD_PAGE_BYTES", MSA2_OFFLOAD_PAGE_BYTES)?;
    m.add_class::<PySamplingParams>()?;
    m.add_class::<PyStopCriteriaEvaluator>()?;
    m.add_class::<PyStatelessTokenSampler>()?;
    m.add_class::<PyLogitProcessorChain>()?;
    m.add_class::<PyByteVocabDetokenizer>()?;
    m.add_class::<PyGrammarBitmaskFsm>()?;
    m.add_class::<PyKvBlockQuantDesc>()?;
    m.add_class::<PyPagedKvPool>()?;
    m.add_class::<PyKvCacheManager>()?;
    m.add_class::<PyPrefixRadixCache>()?;
    m.add_class::<PyLockFreeHdrHistogram>()?;
    m.add_class::<PyTokenBudgetPlanner>()?;
    m.add_class::<PyContinuousBatchScheduler>()?;
    m.add_class::<PyAdmissionGovernanceController>()?;
    m.add_class::<PyOffloadedSparseKvPrefetcher>()?;
    m.add_class::<PyDecodeGraphBucketRunner>()?;
    m.add_class::<PyStateSlotHandle>()?;
    m.add_class::<PyPagedStatePool>()?;
    m.add_class::<PyOnlineSequenceStateTable>()?;
    m.add_class::<PyPreemptionCoordinator>()?;
    m.add_class::<PyLiveTelemetrySidecar>()?;
    m.add_class::<PyBoundedTelemetryRing>()?;
    m.add_class::<PyDisaggConfig>()?;
    m.add_class::<PyInProcessKvTransferBackend>()?;
    m.add_class::<PyDisaggregatedKvTransferPort>()?;
    m.add_class::<PyWeightHotSwapCoordinator>()?;
    m.add_class::<PyMultiLoraBatchDispatcher>()?;
    m.add_class::<PySpeculativeDecodeCoordinator>()?;
    m.add_class::<PyFrontierSpeculativeBridge>()?;
    m.add_class::<PyInMemoryFrameTransport>()?;
    m.add_class::<PyOnlineSubgraphRecSysHook>()?;
    m.add_class::<PyPipelineRegistry>()?;
    m.add_class::<PyServingEngine>()?;
    m.add_class::<PyComposableKvCache>()?;
    m.add_function(wrap_pyfunction!(composable_kv::list_serving_combinations, &m)?)?;
    m.add_function(wrap_pyfunction!(composable_kv::recurrent_kv_effective_slots, &m)?)?;
    m.add_function(wrap_pyfunction!(apply_no_repeat_ngram, &m)?)?;
    m.add_function(wrap_pyfunction!(monotonic_now_ns, &m)?)?;
    m.add_function(wrap_pyfunction!(serve_enum_catalog, &m)?)?;
    m.add_function(wrap_pyfunction!(decision::score_decision_candidates, &m)?)?;
    m.add_function(wrap_pyfunction!(decision::compute_calibration_metrics, &m)?)?;
    m.add_function(wrap_pyfunction!(decision::fit_temperature_newton, &m)?)?;
    m.add_function(wrap_pyfunction!(decision::evaluate_escalation_gate, &m)?)?;
    m.add_function(wrap_pyfunction!(subcubic_kv::py_subcubic_dyadic_eviction_order, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
