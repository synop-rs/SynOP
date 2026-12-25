//! Class 165 — `crates/synop-serve/src/core/decode.rs`:
//! Batch-invariant stateless L0 `Philox4x32` sampler (ADR-002), 32x HBM-compressed L0
//! `BitPackedWord` `GrammarBitmaskFsm`, dyn-compatible `LogitProcessor` & `StreamingDetokenizer`
//! (`0 E0191`, 0 Python dep, incremental multi-byte UTF-8), 48B `SamplingParams`, 40B `SampledTokenOutcome`.

mod json_schema;
mod params;
mod processors;
mod sampler;

pub use json_schema::{
    compile_action_chunk_fsm, ActionConstraintMode, CompiledGrammarFsm, GrammarCompiler,
    JsonSchemaField, JsonSchemaNode, ToolSchemaDef,
};
pub use params::{GrammarBitmaskFsm, SampledTokenOutcome, SamplingParams, StopReason};
pub use processors::{
    EpsilonLogitsWarper, EtaLogitsWarper, LogitProcessor, LogitProcessorChain,
    NoRepeatNGramLogitsProcessor, StopCriteriaEvaluator, TypicalLogitsWarper,
};
pub use sampler::{ByteVocabDetokenizer, StatelessTokenSampler, StreamingDetokenizer};
