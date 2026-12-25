//! PyO3 binding for Layer 5 Production Qwen3.5-4B Hybrid Serving Engine (`synop._core.serve.Qwen35Engine`).

use std::collections::HashMap;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::DenseTensor;
use synop_dtype::ScalarDType;
use synop_nn::qwen35::{Qwen35Config, Qwen35Model};
use synop_serve::{
    HybridKvMode, Qwen35EngineConfig, Qwen35SamplingConfig, Qwen35ServingEngine,
};

use crate::python::{ctx_for_py_device, PyTensor};

use super::serve_err;

fn parse_weight_dtype(name: &str) -> PyResult<ScalarDType> {
    match name.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => Ok(ScalarDType::BF16),
        "float32" | "f32" | "fp32" => Ok(ScalarDType::F32),
        "float16" | "f16" | "fp16" => Ok(ScalarDType::F16),
        other => Err(PyValueError::new_err(format!(
            "unsupported weight_dtype '{other}' (expected bfloat16|float32|float16)"
        ))),
    }
}

/// Native Rust Qwen3.5-4B Hybrid Serving Engine (`TurboQuant × PagedAttention` + `Gated DeltaNet`).
#[pyclass(name = "Qwen35Engine")]
pub struct PyQwen35Engine {
    inner: Qwen35ServingEngine,
}

#[pymethods]
impl PyQwen35Engine {
    /// Loads an official HuggingFace `Qwen/Qwen3.5-4B` directory (`config.json` + sharded `.safetensors`).
    #[staticmethod]
    #[pyo3(signature = (dir, kv_mode="tq3_qjl", num_blocks=512, block_size=16, num_splits=0, weight_dtype="bfloat16", load_vision=true, load_mtp=true, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_hf_dir(
        dir: &str,
        kv_mode: &str,
        num_blocks: usize,
        block_size: usize,
        num_splits: usize,
        weight_dtype: &str,
        load_vision: bool,
        load_mtp: bool,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let mode = HybridKvMode::from_str_name(kv_mode).map_err(serve_err)?;
        let wdt = parse_weight_dtype(weight_dtype)?;
        let ecfg = Qwen35EngineConfig {
            kv_mode: mode,
            num_blocks,
            block_size,
            num_splits,
            enable_mtp: load_mtp,
        };
        let engine = Qwen35ServingEngine::from_hf_dir(ctx, dir, wdt, load_vision, load_mtp, ecfg)
            .map_err(serve_err)?;
        Ok(Self { inner: engine })
    }

    /// Initializes a randomly weighted Qwen3.5 serving engine (`preset="tiny"` or `"4b"`).
    #[staticmethod]
    #[pyo3(signature = (preset="tiny", kv_mode="tq3_qjl", num_blocks=64, block_size=16, num_splits=0, weight_dtype="float32", enable_mtp=false, seed=42, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn new_random(
        preset: &str,
        kv_mode: &str,
        num_blocks: usize,
        block_size: usize,
        num_splits: usize,
        weight_dtype: &str,
        enable_mtp: bool,
        seed: u64,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let mode = HybridKvMode::from_str_name(kv_mode).map_err(serve_err)?;
        let wdt = parse_weight_dtype(weight_dtype)?;
        let cfg = match preset.trim().to_ascii_lowercase().as_str() {
            "tiny" | "tiny_test" => Qwen35Config::tiny_test(),
            "4b" | "qwen3.5-4b" | "qwen35_4b" => Qwen35Config::qwen35_4b(),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown preset '{other}' (expected 'tiny' or '4b')"
                )))
            }
        };
        let ecfg = Qwen35EngineConfig {
            kv_mode: mode,
            num_blocks,
            block_size,
            num_splits,
            enable_mtp,
        };
        let engine = Qwen35ServingEngine::new_random(ctx, cfg, wdt, seed, ecfg).map_err(serve_err)?;
        Ok(Self { inner: engine })
    }

    /// Constructs a `Qwen35Engine` directly from a HuggingFace JSON config string and a
    /// Python `dict[str, synop.Tensor]` state dict (ideal for exact parity testing vs `transformers`).
    #[staticmethod]
    #[pyo3(signature = (config_json, state_dict, kv_mode="tq3_qjl", num_blocks=64, block_size=16, num_splits=0, weight_dtype="float32", enable_mtp=false, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_state_dict(
        config_json: &str,
        state_dict: &Bound<'_, PyDict>,
        kv_mode: &str,
        num_blocks: usize,
        block_size: usize,
        num_splits: usize,
        weight_dtype: &str,
        enable_mtp: bool,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let mode = HybridKvMode::from_str_name(kv_mode).map_err(serve_err)?;
        let wdt = parse_weight_dtype(weight_dtype)?;
        let cfg = Qwen35Config::from_hf_json_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid Qwen3.5 config_json: {e:?}")))?;
        let mut weights: HashMap<String, DenseTensor> = HashMap::with_capacity(state_dict.len());
        for (k_obj, v_obj) in state_dict.iter() {
            let key: String = k_obj.extract()?;
            let tensor: PyRef<'_, PyTensor> = v_obj.extract()?;
            let t_dev = if tensor.inner.device() == ctx.device_handle() {
                tensor.inner.clone()
            } else {
                let src_ctx = crate::python::ctx_for_tensor(&tensor.inner)?;
                tensor
                    .inner
                    .to_device(&src_ctx, &ctx)
                    .map_err(|e| PyRuntimeError::new_err(format!("to_device '{key}': {e:?}")))?
            };
            weights.insert(key, t_dev);
        }
        let model = Qwen35Model::from_weight_map(&ctx, cfg, &mut weights, wdt)
            .map_err(|e| PyRuntimeError::new_err(format!("from_weight_map failed: {e:?}")))?;
        let ecfg = Qwen35EngineConfig {
            kv_mode: mode,
            num_blocks,
            block_size,
            num_splits,
            enable_mtp: enable_mtp && model.mtp.is_some(),
        };
        let engine = Qwen35ServingEngine::from_model(ctx, model, ecfg).map_err(serve_err)?;
        Ok(Self { inner: engine })
    }

    /// Prefills a pure-text prompt and returns last-token logits `[vocab]` (`synop.Tensor`).
    fn prefill(&mut self, seq_id: u64, input_ids: Vec<u32>) -> PyResult<PyTensor> {
        let out = self.inner.prefill(seq_id, &input_ids).map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    /// Prefills a multimodal prompt with spliced `visual_embeds` and explicit 3D `pos_thw [3, 1, S]`.
    fn prefill_multimodal(
        &mut self,
        seq_id: u64,
        input_ids: Vec<u32>,
        visual_embeds: &PyTensor,
        image_token_id: u32,
        pos_thw: &PyTensor,
        next_rope_pos: i32,
    ) -> PyResult<PyTensor> {
        let out = self
            .inner
            .prefill_multimodal(
                seq_id,
                &input_ids,
                &visual_embeds.inner,
                image_token_id,
                &pos_thw.inner,
                next_rope_pos,
            )
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    /// Runs ONE continuous-batching decode step across `seq_ids`, returning logits `[B, vocab]`.
    fn decode_step_batch(
        &mut self,
        seq_ids: Vec<u64>,
        token_ids: Vec<u32>,
    ) -> PyResult<PyTensor> {
        let out = self
            .inner
            .decode_step_batch(&seq_ids, &token_ids)
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    /// Runs ONE lossless 1-step MTP speculative decode step -> `(emitted_tokens, accepted)`.
    fn decode_step_mtp(&mut self, seq_id: u64, current_token: u32) -> PyResult<(Vec<u32>, bool)> {
        self.inner
            .decode_step_mtp(seq_id, current_token)
            .map_err(serve_err)
    }

    /// Encodes flattened image/video patches `[num_patches, patch_dim]` with `grid_thw: list[(T, H, W)]`.
    fn encode_vision(
        &self,
        pixel_values: &PyTensor,
        grid_thw: Vec<(usize, usize, usize)>,
    ) -> PyResult<PyTensor> {
        let g: Vec<[usize; 3]> = grid_thw.into_iter().map(|(t, h, w)| [t, h, w]).collect();
        let out = self
            .inner
            .encode_vision(&pixel_values.inner, &g)
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    /// End-to-end single-sequence generation returning `(generated_token_ids, telemetry_dict)`.
    #[pyo3(signature = (seq_id, prompt_ids, max_new_tokens=64, temperature=0.0, top_p=1.0, eos_token_ids=None, seed=42, use_mtp=false))]
    #[allow(clippy::too_many_arguments)]
    fn generate<'py>(
        &mut self,
        py: Python<'py>,
        seq_id: u64,
        prompt_ids: Vec<u32>,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        eos_token_ids: Option<Vec<u32>>,
        seed: u64,
        use_mtp: bool,
    ) -> PyResult<(Vec<u32>, Bound<'py, PyDict>)> {
        let eos = eos_token_ids.unwrap_or_else(|| {
            vec![self.inner.model.config.text_config.eos_token_id]
        });
        let samp = Qwen35SamplingConfig {
            max_new_tokens,
            temperature,
            top_p,
            eos_token_ids: eos,
            seed,
            use_mtp,
        };
        let (toks, tel) = self
            .inner
            .generate(seq_id, &prompt_ids, &samp)
            .map_err(serve_err)?;
        let d = PyDict::new(py);
        d.set_item("kv_mode", tel.kv_mode.as_str())?;
        d.set_item("prefill_tokens", tel.prefill_tokens)?;
        d.set_item("decode_tokens", tel.decode_tokens)?;
        d.set_item("prefill_ms", tel.prefill_ms)?;
        d.set_item("decode_ms", tel.decode_ms)?;
        d.set_item("prefill_tok_s", tel.prefill_tok_s)?;
        d.set_item("decode_tok_s", tel.decode_tok_s)?;
        d.set_item("weight_bytes", tel.weight_bytes)?;
        d.set_item("kv_pool_allocated_bytes", tel.kv_pool_allocated_bytes)?;
        d.set_item("kv_active_used_bytes", tel.kv_active_used_bytes)?;
        d.set_item("kv_bf16_equiv_used_bytes", tel.kv_bf16_equiv_used_bytes)?;
        d.set_item("kv_compression_ratio", tel.kv_compression_ratio)?;
        d.set_item("deltanet_state_bytes", tel.deltanet_state_bytes)?;
        d.set_item("mtp_drafted", tel.mtp_drafted)?;
        d.set_item("mtp_accepted", tel.mtp_accepted)?;
        d.set_item("mtp_acceptance_rate", tel.mtp_acceptance_rate)?;
        Ok((toks, d))
    }

    fn free_sequence(&mut self, seq_id: u64) {
        self.inner.free_sequence(seq_id);
    }

    fn memory_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.memory_stats();
        let d = PyDict::new(py);
        d.set_item("kv_mode", s.kv_mode.as_str())?;
        d.set_item("num_full_attn_layers", s.num_full_attn_layers)?;
        d.set_item("num_linear_attn_layers", s.num_linear_attn_layers)?;
        d.set_item("block_size", s.block_size)?;
        d.set_item("total_blocks", s.total_blocks)?;
        d.set_item("used_blocks", s.used_blocks)?;
        d.set_item("free_blocks", s.free_blocks)?;
        d.set_item("active_sequences", s.active_sequences)?;
        d.set_item("total_cached_tokens", s.total_cached_tokens)?;
        d.set_item("kv_pool_allocated_bytes", s.kv_pool_allocated_bytes)?;
        d.set_item("kv_active_used_bytes", s.kv_active_used_bytes)?;
        d.set_item("kv_bf16_equiv_used_bytes", s.kv_bf16_equiv_used_bytes)?;
        d.set_item("kv_compression_ratio", s.kv_compression_ratio)?;
        d.set_item("deltanet_state_bytes", s.deltanet_state_bytes)?;
        d.set_item("weight_bytes", self.inner.model.weight_bytes())?;
        Ok(d)
    }

    fn config_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let tc = &self.inner.model.config.text_config;
        let d = PyDict::new(py);
        d.set_item("vocab_size", tc.vocab_size)?;
        d.set_item("hidden_size", tc.hidden_size)?;
        d.set_item("intermediate_size", tc.intermediate_size)?;
        d.set_item("num_hidden_layers", tc.num_hidden_layers)?;
        d.set_item("num_full_attention_layers", tc.full_attention_layer_indices().len())?;
        d.set_item("num_linear_attention_layers", tc.linear_attention_layer_indices().len())?;
        d.set_item("num_attention_heads", tc.num_attention_heads)?;
        d.set_item("num_key_value_heads", tc.num_key_value_heads)?;
        d.set_item("head_dim", tc.head_dim)?;
        d.set_item("rotary_dim", tc.rotary_dim())?;
        d.set_item("has_vision", self.inner.model.vision.is_some())?;
        d.set_item("has_mtp", self.inner.model.mtp.is_some())?;
        d.set_item("kv_mode", self.inner.engine_cfg.kv_mode.as_str())?;
        Ok(d)
    }
}
