//! Submodule `model::tokenizer` (split verbatim from `model.rs`).

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use synop_model::{
    ActionSafetyBounds,
    ByteLevelBpeTokenizer,
    DenseF32ModalityCodec,
    ModalityCodecRegistry,
    ModalityHash,
    ModalityInputCodec,
    ModalityPayload,
    ModalitySpanHeader,
    SpecialTokenIds,
    TokenizerBackend,
    TokenizerLoader,
    TokenizerRegistry,
    UnigramTokenizer,
    WordPieceTokenizer,
    gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::foundation::PyStorageFormat;

use super::{model_err, parse_modality_kind, parse_net_role};

#[pyclass(name = "Tokenizer")]
pub struct PyTokenizer {
    inner: Arc<dyn TokenizerBackend>,
}

#[pymethods]
impl PyTokenizer {
    #[staticmethod]
    fn from_hf_tokenizer_json(json_str: &str) -> PyResult<Self> {
        let inner = TokenizerLoader::from_hf_tokenizer_json(json_str).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn algorithm_name(&self) -> &'static str {
        self.inner.algorithm_name()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id).map(ToString::to_string)
    }

    fn is_special_token(&self, id: u32) -> bool {
        self.inner.is_special_token(id)
    }

    #[pyo3(signature = (text, add_special_tokens=true))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner
            .encode(text, add_special_tokens)
            .map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner
            .decode(&ids, skip_special_tokens)
            .map_err(model_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Tokenizer(algorithm='{}', vocab_size={})",
            self.inner.algorithm_name(),
            self.inner.vocab_size()
        )
    }
}

#[pyfunction]
pub(super) fn modality_requires_fp32_coords(kind: &str) -> PyResult<bool> {
    Ok(parse_modality_kind(kind)?.requires_fp32_coords())
}

#[pyfunction]
pub(super) fn modality_hash<'py>(
    py: Python<'py>,
    kind: &str,
    codec_id: u32,
    shape: Vec<i64>,
    storage_format: &PyStorageFormat,
    raw_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let mk = parse_modality_kind(kind)?;
    let h = ModalityHash::from_payload_bytes(mk, codec_id, &shape, storage_format.inner, raw_bytes);
    Ok(PyBytes::new(py, &h.digest))
}

#[pyclass(name = "ActionSafetyBounds")]
pub struct PyActionSafetyBounds {
    inner: ActionSafetyBounds,
}

#[pymethods]
impl PyActionSafetyBounds {
    #[new]
    #[pyo3(signature = (lower, upper, max_abs_delta=None))]
    fn new(lower: Vec<f32>, upper: Vec<f32>, max_abs_delta: Option<f32>) -> PyResult<Self> {
        let inner = ActionSafetyBounds::new(lower, upper, max_abs_delta).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (chunk, prev_action=None))]
    fn clamp_action_chunk(
        &self,
        chunk: &PyTensor,
        prev_action: Option<Vec<f32>>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .clamp_action_chunk(&ctx, &chunk.inner, prev_action.as_deref())
            .map_err(model_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyfunction]
pub(super) fn gpt2_byte_to_unicode() -> Vec<String> {
    let (b2u, _) = rust_gpt2_byte_to_unicode();
    b2u.iter().map(|c| c.to_string()).collect()
}

#[pyclass(name = "ByteLevelBpeTokenizer", frozen)]
pub struct PyByteLevelBpeTokenizer {
    inner: ByteLevelBpeTokenizer,
}

#[pymethods]
impl PyByteLevelBpeTokenizer {
    #[new]
    #[pyo3(signature = (vocab, merges=vec![], special_tokens=vec![]))]
    fn new(
        vocab: HashMap<String, u32>,
        merges: Vec<(String, String)>,
        special_tokens: Vec<u32>,
    ) -> PyResult<Self> {
        let inner = ByteLevelBpeTokenizer::new(
            vocab,
            &merges,
            &special_tokens,
            SpecialTokenIds::default(),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "WordPieceTokenizer", frozen)]
pub struct PyWordPieceTokenizer {
    inner: WordPieceTokenizer,
}

#[pymethods]
impl PyWordPieceTokenizer {
    #[new]
    #[pyo3(signature = (vocab, continuing_prefix="##", special_tokens=vec![], lowercase=true))]
    fn new(
        vocab: HashMap<String, u32>,
        continuing_prefix: &str,
        special_tokens: Vec<u32>,
        lowercase: bool,
    ) -> PyResult<Self> {
        let inner = WordPieceTokenizer::new(
            vocab,
            continuing_prefix,
            &special_tokens,
            SpecialTokenIds::default(),
            lowercase,
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "UnigramTokenizer", frozen)]
pub struct PyUnigramTokenizer {
    inner: UnigramTokenizer,
}

#[pymethods]
impl PyUnigramTokenizer {
    #[new]
    #[pyo3(signature = (pieces, special_tokens=vec![], add_dummy_prefix=true))]
    fn new(
        pieces: Vec<(String, f64)>,
        special_tokens: Vec<u32>,
        add_dummy_prefix: bool,
    ) -> PyResult<Self> {
        let inner = UnigramTokenizer::new(
            pieces,
            &special_tokens,
            SpecialTokenIds::default(),
            add_dummy_prefix,
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "TokenizerRegistry")]
pub struct PyTokenizerRegistry {
    inner: TokenizerRegistry,
}

#[pymethods]
impl PyTokenizerRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: TokenizerRegistry::new() }
    }

    fn load_hf_tokenizer_json(&self, json_str: &str) -> PyResult<PyTokenizer> {
        let inner = self.inner.load_hf_tokenizer_json(json_str).map_err(model_err)?;
        Ok(PyTokenizer { inner })
    }
}

#[pyclass(name = "ModalityPayload")]
pub struct PyModalityPayload {
    inner: ModalityPayload,
}

#[pymethods]
impl PyModalityPayload {
    #[new]
    fn new(kind: &str, primary: &PyTensor) -> PyResult<Self> {
        let mk = parse_modality_kind(kind)?;
        let inner = ModalityPayload::new(mk, primary.inner.clone()).map_err(model_err)?;
        Ok(Self { inner })
    }

    fn validate(&self) -> PyResult<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[getter]
    fn kind(&self) -> String { format!("{:?}", self.inner.kind) }
}

#[pyclass(name = "ModalityCodecRegistry")]
pub struct PyModalityCodecRegistry {
    inner: ModalityCodecRegistry,
}

#[pymethods]
impl PyModalityCodecRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: ModalityCodecRegistry::new() }
    }

    fn register_dense_f32_input(&self, id: u32, kind: &str, feature_dim: usize) -> PyResult<()> {
        let mk = parse_modality_kind(kind)?;
        let codec: Arc<dyn ModalityInputCodec> = Arc::new(DenseF32ModalityCodec::new(id, mk, feature_dim));
        self.inner.register_input(codec).map_err(model_err)
    }

    fn has_input_codec(&self, kind: &str) -> PyResult<bool> {
        let mk = parse_modality_kind(kind)?;
        Ok(self.inner.input_codec(mk).is_ok())
    }
}

/// Wave 7 Batch 7D: Multimodal span header (`synop_model::ModalitySpanHeader`).
#[pyclass(name = "ModalitySpanHeader", frozen)]
#[derive(Clone, Copy)]
pub struct PyModalitySpanHeader {
    inner: ModalitySpanHeader,
}

#[pymethods]
impl PyModalitySpanHeader {
    #[new]
    #[pyo3(signature = (token_offset, token_len, encoder_role="vision_encoder", kind="vision", flags=0))]
    fn new(
        token_offset: u32,
        token_len: u32,
        encoder_role: &str,
        kind: &str,
        flags: u8,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ModalitySpanHeader {
                mm_hash: ModalityHash::NONE,
                token_offset,
                token_len,
                encoder_role: parse_net_role(encoder_role)?,
                kind: parse_modality_kind(kind)?,
                flags,
                custom_modality_id: 0,
                _pad: [0; 2],
            },
        })
    }

    #[getter]
    fn token_offset(&self) -> u32 { self.inner.token_offset }
    #[getter]
    fn token_len(&self) -> u32 { self.inner.token_len }
    #[getter]
    fn kind(&self) -> String { format!("{:?}", self.inner.kind) }
}
