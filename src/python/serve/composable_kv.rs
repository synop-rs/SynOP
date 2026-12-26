//! PyO3 bindings for Layer 5 Model-Agnostic Composable Serving Stack (`synop._core.serve.ComposableKvCache`).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::ComputeContext;
use synop_serve::{ComposableKvCache, RecurrentKvCacheMode, ServingComboSpec};

use crate::python::{ctx_for_py_device, PyTensor};

use super::serve_err;

#[pyfunction]
pub(super) fn list_serving_combinations() -> Vec<(&'static str, &'static str)> {
    ServingComboSpec::all_supported_presets()
}

#[pyfunction]
pub(super) fn recurrent_kv_effective_slots(mode: &str, max_loops: usize) -> PyResult<usize> {
    let parsed = RecurrentKvCacheMode::from_str_name(mode).map_err(serve_err)?;
    Ok(parsed.effective_loop_slots(max_loops))
}

/// Model-agnostic composable KV cache pairing any `(AttentionExecutionMode, KvCompressionCodec)`.
#[pyclass(name = "ComposableKvCache")]
pub struct PyComposableKvCache {
    ctx: Arc<ComputeContext>,
    inner: ComposableKvCache,
}

#[pymethods]
impl PyComposableKvCache {
    #[new]
    #[pyo3(signature = (mode, codec, num_layers, num_kv_heads, head_dim, block_size=16, num_blocks=256, num_splits=0, num_sink_tokens=4, window_size=256, fp32_sinks=true, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mode: &str,
        codec: &str,
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        num_splits: usize,
        num_sink_tokens: usize,
        window_size: usize,
        fp32_sinks: bool,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = ctx_for_py_device(device)?;
        let spec = ServingComboSpec::from_names(
            mode,
            codec,
            block_size,
            num_blocks,
            num_splits,
            num_sink_tokens,
            window_size,
            fp32_sinks,
        )
        .map_err(serve_err)?;
        let inner =
            ComposableKvCache::new(&ctx, spec, num_layers, num_kv_heads, head_dim).map_err(serve_err)?;
        Ok(Self { ctx, inner })
    }

    fn init_sequence(&mut self, seq_id: u64) {
        self.inner.init_sequence(seq_id);
    }

    fn free_sequence(&mut self, seq_id: u64) {
        self.inner.free_sequence(seq_id);
    }

    fn kv_seq_len(&self, seq_id: u64) -> usize {
        self.inner.kv_seq_len(seq_id)
    }

    fn rewind_sequence(&mut self, seq_id: u64, new_len: usize) -> PyResult<()> {
        self.inner
            .rewind_sequence(&self.ctx, seq_id, new_len)
            .map_err(serve_err)
    }

    fn begin_append(&mut self, seq_id: u64, num_new_tokens: usize) -> PyResult<()> {
        self.inner.begin_append(seq_id, num_new_tokens).map_err(serve_err)
    }

    fn prefill_layer(
        &mut self,
        layer_idx: usize,
        seq_id: u64,
        q_shd: &PyTensor,
        k_shd: &PyTensor,
        v_shd: &PyTensor,
    ) -> PyResult<PyTensor> {
        let out = self
            .inner
            .prefill_layer(&self.ctx, layer_idx, seq_id, &q_shd.inner, &k_shd.inner, &v_shd.inner)
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    fn decode_layer_batch(
        &mut self,
        layer_idx: usize,
        seq_ids: Vec<u64>,
        q_bhd: &PyTensor,
        k_bhd: &PyTensor,
        v_bhd: &PyTensor,
    ) -> PyResult<PyTensor> {
        let out = self
            .inner
            .decode_layer_batch(&self.ctx, layer_idx, &seq_ids, &q_bhd.inner, &k_bhd.inner, &v_bhd.inner)
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    fn verify_layer_causal(
        &mut self,
        layer_idx: usize,
        seq_id: u64,
        q_khd: &PyTensor,
        k_khd: &PyTensor,
        v_khd: &PyTensor,
    ) -> PyResult<PyTensor> {
        let out = self
            .inner
            .verify_layer_causal(&self.ctx, layer_idx, seq_id, &q_khd.inner, &k_khd.inner, &v_khd.inner)
            .map_err(serve_err)?;
        Ok(PyTensor { inner: out })
    }

    fn memory_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.memory_stats();
        let d = PyDict::new(py);
        d.set_item("mode", s.mode)?;
        d.set_item("codec", s.codec)?;
        d.set_item("combo_label", s.combo_label)?;
        d.set_item("num_layers", s.num_layers)?;
        d.set_item("active_sequences", s.active_sequences)?;
        d.set_item("total_cached_tokens", s.total_cached_tokens)?;
        d.set_item("total_seen_tokens", s.total_seen_tokens)?;
        d.set_item("kv_pool_allocated_bytes", s.kv_pool_allocated_bytes)?;
        d.set_item("kv_active_used_bytes", s.kv_active_used_bytes)?;
        d.set_item("kv_bf16_equiv_used_bytes", s.kv_bf16_equiv_used_bytes)?;
        d.set_item("kv_compression_ratio", s.kv_compression_ratio)?;
        d.set_item("sink_tokens_pinned", s.sink_tokens_pinned)?;
        d.set_item("window_evictions", s.window_evictions)?;
        d.set_item("used_blocks", s.used_blocks)?;
        d.set_item("free_blocks", s.free_blocks)?;
        Ok(d)
    }
}
