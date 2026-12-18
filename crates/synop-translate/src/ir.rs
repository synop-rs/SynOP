//! Central SynOP Canonical Model IR (`SynopCanonicalModel`) — the mandatory hub
//! through which PyTorch, HuggingFace `transformers`, JAX (`flax.linen` / `flax.nnx`),
//! and SynOP Rust/Python models pass for purification, weight normalization, live
//! numerical certification, and multi-target code projection.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()` in production paths.

use core::fmt::{self, Write as _};
use std::collections::BTreeMap;

/// Schema version for serialized `SynopCanonicalModel` JSON.
pub const CANONICAL_IR_SCHEMA_VERSION: u32 = 1;

/// Error type for all `synop-translate` hub operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslateError {
    InvalidArgument(String),
    ParseError(String),
    UnsupportedDialect(String),
    UnsupportedOp(String),
    VerificationFailed(String),
    WeightMismatch(String),
    ExecutionError(String),
}

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(s) => write!(f, "TranslateError::InvalidArgument: {s}"),
            Self::ParseError(s) => write!(f, "TranslateError::ParseError: {s}"),
            Self::UnsupportedDialect(s) => write!(f, "TranslateError::UnsupportedDialect: {s}"),
            Self::UnsupportedOp(s) => write!(f, "TranslateError::UnsupportedOp: {s}"),
            Self::VerificationFailed(s) => write!(f, "TranslateError::VerificationFailed: {s}"),
            Self::WeightMismatch(s) => write!(f, "TranslateError::WeightMismatch: {s}"),
            Self::ExecutionError(s) => write!(f, "TranslateError::ExecutionError: {s}"),
        }
    }
}

impl std::error::Error for TranslateError {}

pub type TranslateResult<T> = Result<T, TranslateError>;

/// Supported source and target ML framework dialects orbiting the SynOP hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FrameworkDialect {
    SynopRust,
    SynopPython,
    PyTorch,
    HuggingFace,
    JaxFlaxLinen,
    JaxFlaxNnx,
    JaxPure,
}

impl FrameworkDialect {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SynopRust => "synop_rust",
            Self::SynopPython => "synop_python",
            Self::PyTorch => "pytorch",
            Self::HuggingFace => "huggingface",
            Self::JaxFlaxLinen => "jax_flax_linen",
            Self::JaxFlaxNnx => "jax_flax_nnx",
            Self::JaxPure => "jax_pure",
        }
    }

    pub fn parse(raw: &str) -> TranslateResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "synop" | "synop_rust" | "rust" => Ok(Self::SynopRust),
            "synop_python" | "synop_py" => Ok(Self::SynopPython),
            "pytorch" | "torch" | "pt" => Ok(Self::PyTorch),
            "huggingface" | "hf" | "transformers" => Ok(Self::HuggingFace),
            "jax" | "flax" | "flax_linen" | "jax_flax" | "jax_flax_linen" | "linen" => {
                Ok(Self::JaxFlaxLinen)
            }
            "flax_nnx" | "nnx" | "jax_flax_nnx" => Ok(Self::JaxFlaxNnx),
            "jax_pure" | "pure_jax" => Ok(Self::JaxPure),
            other => Err(TranslateError::UnsupportedDialect(format!(
                "unknown framework dialect `{other}`"
            ))),
        }
    }
}

/// Canonical scalar dtype carried across framework boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalDType {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    U32,
    Bool,
}

impl CanonicalDType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::Bool => "bool",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "float16" | "half" => Self::F16,
            "bf16" | "bfloat16" => Self::BF16,
            "f64" | "float64" | "double" => Self::F64,
            "i64" | "int64" | "long" => Self::I64,
            "i32" | "int32" | "int" => Self::I32,
            "u32" | "uint32" => Self::U32,
            "bool" | "boolean" => Self::Bool,
            _ => Self::F32,
        }
    }
}

/// Canonical tensor memory layout semantics (used by `WeightTranslator` for transpositions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorLayout {
    RowMajor,
    /// Linear weight `[out_features, in_features]` (SynOP & PyTorch canonical).
    OutIn,
    /// Dense kernel `[in_features, out_features]` (JAX / Flax canonical).
    InOut,
    /// Conv2d kernel `[out_c, in_c, kH, kW]` (SynOP & PyTorch canonical).
    Oihw,
    /// Conv2d kernel `[kH, kW, in_c, out_c]` (JAX / Flax canonical).
    Hwio,
    Nchw,
    Nhwc,
}

impl TensorLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RowMajor => "row_major",
            Self::OutIn => "out_in",
            Self::InOut => "in_out",
            Self::Oihw => "oihw",
            Self::Hwio => "hwio",
            Self::Nchw => "nchw",
            Self::Nhwc => "nhwc",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "out_in" => Self::OutIn,
            "in_out" => Self::InOut,
            "oihw" => Self::Oihw,
            "hwio" => Self::Hwio,
            "nchw" => Self::Nchw,
            "nhwc" => Self::Nhwc,
            _ => Self::RowMajor,
        }
    }
}

/// Semantic role of a parameter or state tensor in a canonical model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamRole {
    Weight,
    Bias,
    Buffer,
    TiedAlias,
}

impl ParamRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Bias => "bias",
            Self::Buffer => "buffer",
            Self::TiedAlias => "tied_alias",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bias" => Self::Bias,
            "buffer" => Self::Buffer,
            "tied_alias" => Self::TiedAlias,
            _ => Self::Weight,
        }
    }
}

/// Typed input or output port of a canonical model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPort {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: CanonicalDType,
}

impl TensorPort {
    pub fn new(name: impl Into<String>, shape: Vec<i64>, dtype: CanonicalDType) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype,
        }
    }
}

/// Canonical parameter inventory entry (in SynOP canonical layout: `OutIn`, `Oihw`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: CanonicalDType,
    pub role: ParamRole,
    pub layout: TensorLayout,
    pub tied_to: Option<String>,
}

/// High-level module / layer vocabulary shared across all frameworks via SynOP hub.
#[derive(Debug, Clone, PartialEq)]
pub enum LayerKind {
    Linear {
        in_features: usize,
        out_features: usize,
        bias: bool,
    },
    Embedding {
        vocab_size: usize,
        embed_dim: usize,
    },
    RmsNorm {
        dim: usize,
        eps: f64,
    },
    LayerNorm {
        dim: usize,
        eps: f64,
        elementwise_affine: bool,
    },
    GroupNorm {
        num_groups: usize,
        num_channels: usize,
        eps: f64,
    },
    Conv2d {
        in_channels: usize,
        out_channels: usize,
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
        bias: bool,
    },
    MultiHeadAttention {
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f64,
        causal: bool,
        bias: bool,
    },
    MlaAttention {
        hidden_size: usize,
        num_heads: usize,
        kv_lora_rank: usize,
        q_lora_rank: usize,
        rope_head_dim: usize,
    },
    SwiGluMlp {
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
    },
    GeluMlp {
        hidden_size: usize,
        intermediate_size: usize,
        bias: bool,
    },
    MoeBlock {
        hidden_size: usize,
        intermediate_size: usize,
        num_experts: usize,
        top_k: usize,
    },
    SsmMamba {
        hidden_size: usize,
        state_size: usize,
        conv_kernel: usize,
    },
    TransformerBlock {
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        intermediate_size: usize,
        rms_norm_eps: f64,
        rope_theta: f64,
        pre_norm: bool,
        swiglu: bool,
    },
    Dropout {
        p: f64,
    },
    Custom {
        op_name: String,
        attrs: BTreeMap<String, String>,
    },
}

/// Named layer registered in a `SynopCanonicalModel`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub name: String,
    pub kind: LayerKind,
}

impl LayerSpec {
    pub fn new(name: impl Into<String>, kind: LayerKind) -> Self {
        Self {
            name: name.into(),
            kind,
        }
    }
}

/// Pure SSA graph operation inside `SynopCanonicalModel::nodes`.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphOp {
    CallLayer { layer_name: String },
    Add,
    Sub,
    Mul,
    MatMul { transpose_b: bool },
    Scale { factor: f64 },
    Silu,
    Gelu,
    Relu,
    Tanh,
    Sigmoid,
    Softmax { dim: i32 },
    LogSoftmax { dim: i32 },
    Reshape { shape: Vec<i64> },
    Transpose { dim0: i32, dim1: i32 },
    CausalMask,
    ResidualAdd,
    RandomNormal { prng_key: String, shape: Vec<i64> },
    /// Emitted by AST ingest when source used an in-place mutation (`x += y`, `relu_`) so
    /// `DialectVerifier` explicitly records purification to pure functional SSA.
    InPlaceFlagged { original_op: String },
    CustomOp {
        name: String,
        attrs: BTreeMap<String, String>,
    },
}

/// Single SSA node in the canonical forward computation graph.
#[derive(Debug, Clone, PartialEq)]
pub struct IrNode {
    pub id: String,
    pub op: GraphOp,
    pub inputs: Vec<String>,
    pub output_shape: Vec<i64>,
    pub output_dtype: CanonicalDType,
    pub mask_safe: bool,
}

impl IrNode {
    pub fn new(id: impl Into<String>, op: GraphOp, inputs: Vec<String>) -> Self {
        Self {
            id: id.into(),
            op,
            inputs,
            output_shape: Vec::new(),
            output_dtype: CanonicalDType::F32,
            mask_safe: false,
        }
    }
}

/// Auditable log entry for an automatic purification or rewrite performed at the SynOP hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteRecord {
    pub kind: String,
    pub location: String,
    pub detail: String,
}

/// Single canonical source of truth for cross-framework model translation and autonomous code weaving.
#[derive(Debug, Clone, PartialEq)]
pub struct SynopCanonicalModel {
    pub schema_version: u32,
    pub name: String,
    pub source_dialect: FrameworkDialect,
    pub architecture_family: String,
    pub inputs: Vec<TensorPort>,
    pub outputs: Vec<TensorPort>,
    pub layers: Vec<LayerSpec>,
    pub nodes: Vec<IrNode>,
    pub params: Vec<ParamSpec>,
    pub metadata: BTreeMap<String, String>,
    pub rewrites: Vec<RewriteRecord>,
}

impl SynopCanonicalModel {
    pub fn new(
        name: impl Into<String>,
        source_dialect: FrameworkDialect,
        architecture_family: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: CANONICAL_IR_SCHEMA_VERSION,
            name: name.into(),
            source_dialect,
            architecture_family: architecture_family.into(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            layers: Vec::new(),
            nodes: Vec::new(),
            params: Vec::new(),
            metadata: BTreeMap::new(),
            rewrites: Vec::new(),
        }
    }

    pub fn add_input(&mut self, name: impl Into<String>, shape: Vec<i64>, dtype: CanonicalDType) {
        self.inputs.push(TensorPort::new(name, shape, dtype));
    }

    pub fn add_output(&mut self, name: impl Into<String>, shape: Vec<i64>, dtype: CanonicalDType) {
        self.outputs.push(TensorPort::new(name, shape, dtype));
    }

    pub fn add_layer(&mut self, name: impl Into<String>, kind: LayerKind) {
        self.layers.push(LayerSpec::new(name, kind));
    }

    pub fn add_node(&mut self, node: IrNode) {
        self.nodes.push(node);
    }

    /// Synthesizes canonical SynOP parameter inventory (`OutIn`, `Oihw`, unfused Q/K/V) from `layers`.
    pub fn synthesize_canonical_params(&mut self) {
        self.params.clear();
        let mut first_embed: Option<String> = None;
        let tie_emb = self
            .metadata
            .get("tie_word_embeddings")
            .is_some_and(|v| v == "true");

        for layer in &self.layers {
            let p = &layer.name;
            match &layer.kind {
                LayerKind::Linear {
                    in_features,
                    out_features,
                    bias,
                } => {
                    let is_lm_head = p == "lm_head" || p.ends_with(".lm_head");
                    let tied = if tie_emb && is_lm_head {
                        first_embed.clone()
                    } else {
                        None
                    };
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*out_features as i64, *in_features as i64],
                        dtype: CanonicalDType::F32,
                        role: if tied.is_some() {
                            ParamRole::TiedAlias
                        } else {
                            ParamRole::Weight
                        },
                        layout: TensorLayout::OutIn,
                        tied_to: tied,
                    });
                    if *bias {
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*out_features as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::Embedding {
                    vocab_size,
                    embed_dim,
                } => {
                    let wname = format!("{p}.weight");
                    if first_embed.is_none() {
                        first_embed = Some(wname.clone());
                    }
                    self.params.push(ParamSpec {
                        name: wname,
                        shape: vec![*vocab_size as i64, *embed_dim as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::RmsNorm { dim, .. } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*dim as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::LayerNorm {
                    dim,
                    elementwise_affine,
                    ..
                } => {
                    if *elementwise_affine {
                        self.params.push(ParamSpec {
                            name: format!("{p}.weight"),
                            shape: vec![*dim as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*dim as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::GroupNorm { num_channels, .. } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*num_channels as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.bias"),
                        shape: vec![*num_channels as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Bias,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel_h,
                    kernel_w,
                    bias,
                    ..
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![
                            *out_channels as i64,
                            *in_channels as i64,
                            *kernel_h as i64,
                            *kernel_w as i64,
                        ],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::Oihw,
                        tied_to: None,
                    });
                    if *bias {
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*out_channels as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::MultiHeadAttention {
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    bias,
                    ..
                } => {
                    let q_dim = num_heads * head_dim;
                    let kv_dim = num_kv_heads * head_dim;
                    for (proj, out_d, in_d) in [
                        ("q_proj", q_dim, *hidden_size),
                        ("k_proj", kv_dim, *hidden_size),
                        ("v_proj", kv_dim, *hidden_size),
                        ("o_proj", *hidden_size, q_dim),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::MlaAttention {
                    hidden_size,
                    num_heads,
                    kv_lora_rank,
                    q_lora_rank,
                    rope_head_dim,
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.q_a_proj.weight"),
                        shape: vec![*q_lora_rank as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.kv_a_proj.weight"),
                        shape: vec![(*kv_lora_rank + *rope_head_dim) as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.o_proj.weight"),
                        shape: vec![*hidden_size as i64, (*num_heads * *rope_head_dim) as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                }
                LayerKind::SwiGluMlp {
                    hidden_size,
                    intermediate_size,
                    bias,
                } => {
                    for (proj, out_d, in_d) in [
                        ("gate_proj", *intermediate_size, *hidden_size),
                        ("up_proj", *intermediate_size, *hidden_size),
                        ("down_proj", *hidden_size, *intermediate_size),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::GeluMlp {
                    hidden_size,
                    intermediate_size,
                    bias,
                } => {
                    for (proj, out_d, in_d) in [
                        ("fc1", *intermediate_size, *hidden_size),
                        ("fc2", *hidden_size, *intermediate_size),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::MoeBlock {
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    ..
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.gate.weight"),
                        shape: vec![*num_experts as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    for e in 0..*num_experts {
                        for (proj, out_d, in_d) in [
                            ("w1", *intermediate_size, *hidden_size),
                            ("w2", *hidden_size, *intermediate_size),
                            ("w3", *intermediate_size, *hidden_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.experts.{e}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::SsmMamba {
                    hidden_size,
                    state_size,
                    conv_kernel,
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.in_proj.weight"),
                        shape: vec![(*hidden_size * 2) as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.conv1d.weight"),
                        shape: vec![*hidden_size as i64, 1, *conv_kernel as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.A_log"),
                        shape: vec![*hidden_size as i64, *state_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.out_proj.weight"),
                        shape: vec![*hidden_size as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                }
                LayerKind::TransformerBlock {
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    intermediate_size,
                    swiglu,
                    ..
                } => {
                    let head_dim = if *num_heads > 0 {
                        hidden_size / num_heads
                    } else {
                        *hidden_size
                    };
                    let q_dim = num_heads * head_dim;
                    let kv_dim = num_kv_heads * head_dim;
                    self.params.push(ParamSpec {
                        name: format!("{p}.input_layernorm.weight"),
                        shape: vec![*hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    for (proj, out_d, in_d) in [
                        ("self_attn.q_proj", q_dim, *hidden_size),
                        ("self_attn.k_proj", kv_dim, *hidden_size),
                        ("self_attn.v_proj", kv_dim, *hidden_size),
                        ("self_attn.o_proj", *hidden_size, q_dim),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                    }
                    self.params.push(ParamSpec {
                        name: format!("{p}.post_attention_layernorm.weight"),
                        shape: vec![*hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    if *swiglu {
                        for (proj, out_d, in_d) in [
                            ("mlp.gate_proj", *intermediate_size, *hidden_size),
                            ("mlp.up_proj", *intermediate_size, *hidden_size),
                            ("mlp.down_proj", *hidden_size, *intermediate_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    } else {
                        for (proj, out_d, in_d) in [
                            ("mlp.fc1", *intermediate_size, *hidden_size),
                            ("mlp.fc2", *hidden_size, *intermediate_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::Dropout { .. } | LayerKind::Custom { .. } => {}
            }
        }
    }

    /// Serializes this `SynopCanonicalModel` into strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(4096);
        let _ = write!(
            s,
            "{{\"schema_version\":{},\"name\":{},\"source_dialect\":{},\"architecture_family\":{},",
            self.schema_version,
            json_str(&self.name),
            json_str(self.source_dialect.as_str()),
            json_str(&self.architecture_family),
        );
        s.push_str("\"inputs\":[");
        for (i, p) in self.inputs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_port(&mut s, p);
        }
        s.push_str("],\"outputs\":[");
        for (i, p) in self.outputs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_port(&mut s, p);
        }
        s.push_str("],\"layers\":[");
        for (i, l) in self.layers.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_layer(&mut s, l);
        }
        s.push_str("],\"nodes\":[");
        for (i, n) in self.nodes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_node(&mut s, n);
        }
        s.push_str("],\"params\":[");
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_param(&mut s, p);
        }
        s.push_str("],\"metadata\":{");
        for (i, (k, v)) in self.metadata.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{}:{}", json_str(k), json_str(v));
        }
        s.push_str("},\"rewrites\":[");
        for (i, r) in self.rewrites.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"kind\":{},\"location\":{},\"detail\":{}}}",
                json_str(&r.kind),
                json_str(&r.location),
                json_str(&r.detail)
            );
        }
        s.push_str("]}");
        s
    }

    /// Parses a `SynopCanonicalModel` from strict RFC 8259 JSON (zero external crates).
    pub fn from_json(raw: &str) -> TranslateResult<Self> {
        let val = parse_json(raw)?;
        let obj = val
            .as_obj()
            .ok_or_else(|| TranslateError::ParseError("root must be a JSON object".to_owned()))?;
        let name = obj
            .get("name")
            .and_then(JsonVal::as_str)
            .unwrap_or("SynopModel")
            .to_owned();
        let source_dialect = obj
            .get("source_dialect")
            .and_then(JsonVal::as_str)
            .map(FrameworkDialect::parse)
            .transpose()?
            .unwrap_or(FrameworkDialect::SynopRust);
        let architecture_family = obj
            .get("architecture_family")
            .and_then(JsonVal::as_str)
            .unwrap_or("custom")
            .to_owned();
        let mut model = Self::new(name, source_dialect, architecture_family);
        if let Some(v) = obj.get("schema_version").and_then(JsonVal::as_u64) {
            model.schema_version = v as u32;
        }
        if let Some(arr) = obj.get("inputs").and_then(JsonVal::as_arr) {
            for item in arr {
                model.inputs.push(parse_port(item)?);
            }
        }
        if let Some(arr) = obj.get("outputs").and_then(JsonVal::as_arr) {
            for item in arr {
                model.outputs.push(parse_port(item)?);
            }
        }
        if let Some(arr) = obj.get("layers").and_then(JsonVal::as_arr) {
            for item in arr {
                model.layers.push(parse_layer(item)?);
            }
        }
        if let Some(arr) = obj.get("nodes").and_then(JsonVal::as_arr) {
            for item in arr {
                model.nodes.push(parse_node(item)?);
            }
        }
        if let Some(arr) = obj.get("params").and_then(JsonVal::as_arr) {
            for item in arr {
                model.params.push(parse_param(item)?);
            }
        }
        if let Some(meta) = obj.get("metadata").and_then(JsonVal::as_obj) {
            for (k, v) in meta {
                let sv = match v {
                    JsonVal::Str(s) => s.clone(),
                    JsonVal::Num(n) => format!("{n}"),
                    JsonVal::Bool(b) => b.to_string(),
                    _ => continue,
                };
                model.metadata.insert(k.clone(), sv);
            }
        }
        if let Some(arr) = obj.get("rewrites").and_then(JsonVal::as_arr) {
            for item in arr {
                if let Some(ro) = item.as_obj() {
                    model.rewrites.push(RewriteRecord {
                        kind: ro.get("kind").and_then(JsonVal::as_str).unwrap_or("").to_owned(),
                        location: ro
                            .get("location")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        detail: ro
                            .get("detail")
                            .and_then(JsonVal::as_str)
                            .unwrap_or("")
                            .to_owned(),
                    });
                }
            }
        }
        if model.params.is_empty() && !model.layers.is_empty() {
            model.synthesize_canonical_params();
        }
        Ok(model)
    }
}

// ============================================================================
// Zero-Dependency JSON Writer & Recursive-Descent Parser Helpers
// ============================================================================

pub(crate) fn json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_owned()
    }
}

fn write_i64_slice(out: &mut String, xs: &[i64]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
}

fn write_port(out: &mut String, p: &TensorPort) {
    let _ = write!(out, "{{\"name\":{},\"shape\":", json_str(&p.name));
    write_i64_slice(out, &p.shape);
    let _ = write!(out, ",\"dtype\":{}}}", json_str(p.dtype.as_str()));
}

fn write_param(out: &mut String, p: &ParamSpec) {
    let _ = write!(out, "{{\"name\":{},\"shape\":", json_str(&p.name));
    write_i64_slice(out, &p.shape);
    let _ = write!(
        out,
        ",\"dtype\":{},\"role\":{},\"layout\":{},\"tied_to\":",
        json_str(p.dtype.as_str()),
        json_str(p.role.as_str()),
        json_str(p.layout.as_str()),
    );
    match &p.tied_to {
        Some(t) => out.push_str(&json_str(t)),
        None => out.push_str("null"),
    }
    out.push('}');
}

fn write_layer(out: &mut String, l: &LayerSpec) {
    let _ = write!(out, "{{\"name\":{},", json_str(&l.name));
    match &l.kind {
        LayerKind::Linear {
            in_features,
            out_features,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"linear\",\"in_features\":{in_features},\"out_features\":{out_features},\"bias\":{bias}"
            );
        }
        LayerKind::Embedding {
            vocab_size,
            embed_dim,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"embedding\",\"vocab_size\":{vocab_size},\"embed_dim\":{embed_dim}"
            );
        }
        LayerKind::RmsNorm { dim, eps } => {
            let _ = write!(
                out,
                "\"kind\":\"rmsnorm\",\"dim\":{dim},\"eps\":{}",
                json_f64(*eps)
            );
        }
        LayerKind::LayerNorm {
            dim,
            eps,
            elementwise_affine,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"layernorm\",\"dim\":{dim},\"eps\":{},\"elementwise_affine\":{elementwise_affine}",
                json_f64(*eps)
            );
        }
        LayerKind::GroupNorm {
            num_groups,
            num_channels,
            eps,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"groupnorm\",\"num_groups\":{num_groups},\"num_channels\":{num_channels},\"eps\":{}",
                json_f64(*eps)
            );
        }
        LayerKind::Conv2d {
            in_channels,
            out_channels,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"conv2d\",\"in_channels\":{in_channels},\"out_channels\":{out_channels},\"kernel_h\":{kernel_h},\"kernel_w\":{kernel_w},\"stride_h\":{stride_h},\"stride_w\":{stride_w},\"pad_h\":{pad_h},\"pad_w\":{pad_w},\"bias\":{bias}"
            );
        }
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"mha\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"num_kv_heads\":{num_kv_heads},\"head_dim\":{head_dim},\"rope_theta\":{},\"causal\":{causal},\"bias\":{bias}",
                json_f64(*rope_theta)
            );
        }
        LayerKind::MlaAttention {
            hidden_size,
            num_heads,
            kv_lora_rank,
            q_lora_rank,
            rope_head_dim,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"mla\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"kv_lora_rank\":{kv_lora_rank},\"q_lora_rank\":{q_lora_rank},\"rope_head_dim\":{rope_head_dim}"
            );
        }
        LayerKind::SwiGluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"swiglu_mlp\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"bias\":{bias}"
            );
        }
        LayerKind::GeluMlp {
            hidden_size,
            intermediate_size,
            bias,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"gelu_mlp\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"bias\":{bias}"
            );
        }
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"moe\",\"hidden_size\":{hidden_size},\"intermediate_size\":{intermediate_size},\"num_experts\":{num_experts},\"top_k\":{top_k}"
            );
        }
        LayerKind::SsmMamba {
            hidden_size,
            state_size,
            conv_kernel,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"ssm_mamba\",\"hidden_size\":{hidden_size},\"state_size\":{state_size},\"conv_kernel\":{conv_kernel}"
            );
        }
        LayerKind::TransformerBlock {
            hidden_size,
            num_heads,
            num_kv_heads,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            pre_norm,
            swiglu,
        } => {
            let _ = write!(
                out,
                "\"kind\":\"transformer_block\",\"hidden_size\":{hidden_size},\"num_heads\":{num_heads},\"num_kv_heads\":{num_kv_heads},\"intermediate_size\":{intermediate_size},\"rms_norm_eps\":{},\"rope_theta\":{},\"pre_norm\":{pre_norm},\"swiglu\":{swiglu}",
                json_f64(*rms_norm_eps),
                json_f64(*rope_theta)
            );
        }
        LayerKind::Dropout { p } => {
            let _ = write!(out, "\"kind\":\"dropout\",\"p\":{}", json_f64(*p));
        }
        LayerKind::Custom { op_name, attrs } => {
            let _ = write!(out, "\"kind\":\"custom\",\"op_name\":{},\"attrs\":{{", json_str(op_name));
            for (i, (k, v)) in attrs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", json_str(k), json_str(v));
            }
            out.push('}');
        }
    }
    out.push('}');
}

fn write_node(out: &mut String, n: &IrNode) {
    let _ = write!(out, "{{\"id\":{},\"inputs\":[", json_str(&n.id));
    for (i, inp) in n.inputs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_str(inp));
    }
    out.push_str("],\"output_shape\":");
    write_i64_slice(out, &n.output_shape);
    let _ = write!(
        out,
        ",\"output_dtype\":{},\"mask_safe\":{},",
        json_str(n.output_dtype.as_str()),
        n.mask_safe
    );
    match &n.op {
        GraphOp::CallLayer { layer_name } => {
            let _ = write!(out, "\"op\":\"call_layer\",\"layer_name\":{}", json_str(layer_name));
        }
        GraphOp::Add => out.push_str("\"op\":\"add\""),
        GraphOp::Sub => out.push_str("\"op\":\"sub\""),
        GraphOp::Mul => out.push_str("\"op\":\"mul\""),
        GraphOp::MatMul { transpose_b } => {
            let _ = write!(out, "\"op\":\"matmul\",\"transpose_b\":{transpose_b}");
        }
        GraphOp::Scale { factor } => {
            let _ = write!(out, "\"op\":\"scale\",\"factor\":{}", json_f64(*factor));
        }
        GraphOp::Silu => out.push_str("\"op\":\"silu\""),
        GraphOp::Gelu => out.push_str("\"op\":\"gelu\""),
        GraphOp::Relu => out.push_str("\"op\":\"relu\""),
        GraphOp::Tanh => out.push_str("\"op\":\"tanh\""),
        GraphOp::Sigmoid => out.push_str("\"op\":\"sigmoid\""),
        GraphOp::Softmax { dim } => {
            let _ = write!(out, "\"op\":\"softmax\",\"dim\":{dim}");
        }
        GraphOp::LogSoftmax { dim } => {
            let _ = write!(out, "\"op\":\"log_softmax\",\"dim\":{dim}");
        }
        GraphOp::Reshape { shape } => {
            out.push_str("\"op\":\"reshape\",\"shape\":");
            write_i64_slice(out, shape);
        }
        GraphOp::Transpose { dim0, dim1 } => {
            let _ = write!(out, "\"op\":\"transpose\",\"dim0\":{dim0},\"dim1\":{dim1}");
        }
        GraphOp::CausalMask => out.push_str("\"op\":\"causal_mask\""),
        GraphOp::ResidualAdd => out.push_str("\"op\":\"residual_add\""),
        GraphOp::RandomNormal { prng_key, shape } => {
            let _ = write!(out, "\"op\":\"random_normal\",\"prng_key\":{},\"shape\":", json_str(prng_key));
            write_i64_slice(out, shape);
        }
        GraphOp::InPlaceFlagged { original_op } => {
            let _ = write!(
                out,
                "\"op\":\"inplace_flagged\",\"original_op\":{}",
                json_str(original_op)
            );
        }
        GraphOp::CustomOp { name, attrs } => {
            let _ = write!(out, "\"op\":\"custom\",\"name\":{},\"attrs\":{{", json_str(name));
            for (i, (k, v)) in attrs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", json_str(k), json_str(v));
            }
            out.push('}');
        }
    }
    out.push('}');
}

#[derive(Debug, Clone)]
pub(crate) enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub(crate) fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub(crate) fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub(crate) fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|v| v as i64)
    }
    pub(crate) fn as_u64(&self) -> Option<u64> {
        self.as_f64().filter(|&v| v >= 0.0).map(|v| v as u64)
    }
    pub(crate) fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }
    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> TranslateResult<JsonVal> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(TranslateError::ParseError(format!(
                "unexpected JSON char '{}' at byte {}",
                c as char, self.pos
            ))),
            None => Err(TranslateError::ParseError("unexpected EOF in JSON".to_owned())),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> TranslateResult<JsonVal> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(TranslateError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_str(&mut self) -> TranslateResult<String> {
        if self.peek() != Some(b'"') {
            return Err(TranslateError::ParseError("expected '\"'".to_owned()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| TranslateError::ParseError("unterminated escape".to_owned()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| TranslateError::ParseError("bad \\u escape".to_owned()))?;
                        self.pos += 4;
                        let hs = core::str::from_utf8(hex)
                            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
                        let code = u32::from_str_radix(hs, 16)
                            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.pos - 1;
                let rest = &self.bytes[start..];
                let s = core::str::from_utf8(rest)
                    .map_err(|e| TranslateError::ParseError(format!("invalid UTF-8: {e}")))?;
                let ch = s
                    .chars()
                    .next()
                    .ok_or_else(|| TranslateError::ParseError("empty UTF-8".to_owned()))?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        Err(TranslateError::ParseError("unterminated string".to_owned()))
    }

    fn parse_num(&mut self) -> TranslateResult<JsonVal> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| TranslateError::ParseError(e.to_string()))?;
        let n = s
            .parse::<f64>()
            .map_err(|e| TranslateError::ParseError(format!("bad JSON number `{s}`: {e}")))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> TranslateResult<JsonVal> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => {
                    return Err(TranslateError::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_obj(&mut self) -> TranslateResult<JsonVal> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(TranslateError::ParseError(format!(
                    "expected ':' at byte {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => {
                    return Err(TranslateError::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

pub(crate) fn parse_json(raw: &str) -> TranslateResult<JsonVal> {
    let mut p = JsonParser::new(raw);
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(TranslateError::ParseError(format!(
            "trailing bytes after JSON value at byte {}",
            p.pos
        )));
    }
    Ok(val)
}

fn parse_i64_vec(v: Option<&JsonVal>) -> Vec<i64> {
    v.and_then(JsonVal::as_arr)
        .map(|a| a.iter().filter_map(JsonVal::as_i64).collect())
        .unwrap_or_default()
}

fn parse_port(v: &JsonVal) -> TranslateResult<TensorPort> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("port must be object".to_owned()))?;
    let name = o.get("name").and_then(JsonVal::as_str).unwrap_or("x").to_owned();
    let shape = parse_i64_vec(o.get("shape"));
    let dtype = o
        .get("dtype")
        .and_then(JsonVal::as_str)
        .map(CanonicalDType::parse)
        .unwrap_or(CanonicalDType::F32);
    Ok(TensorPort { name, shape, dtype })
}

fn parse_param(v: &JsonVal) -> TranslateResult<ParamSpec> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("param must be object".to_owned()))?;
    Ok(ParamSpec {
        name: o.get("name").and_then(JsonVal::as_str).unwrap_or("").to_owned(),
        shape: parse_i64_vec(o.get("shape")),
        dtype: o
            .get("dtype")
            .and_then(JsonVal::as_str)
            .map(CanonicalDType::parse)
            .unwrap_or(CanonicalDType::F32),
        role: o
            .get("role")
            .and_then(JsonVal::as_str)
            .map(ParamRole::parse)
            .unwrap_or(ParamRole::Weight),
        layout: o
            .get("layout")
            .and_then(JsonVal::as_str)
            .map(TensorLayout::parse)
            .unwrap_or(TensorLayout::RowMajor),
        tied_to: o.get("tied_to").and_then(JsonVal::as_str).map(ToOwned::to_owned),
    })
}

fn parse_layer(v: &JsonVal) -> TranslateResult<LayerSpec> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("layer must be object".to_owned()))?;
    let name = o.get("name").and_then(JsonVal::as_str).unwrap_or("layer").to_owned();
    let kind_s = o.get("kind").and_then(JsonVal::as_str).unwrap_or("custom");
    let kind = match kind_s {
        "linear" => LayerKind::Linear {
            in_features: o.get("in_features").and_then(JsonVal::as_usize).unwrap_or(1),
            out_features: o.get("out_features").and_then(JsonVal::as_usize).unwrap_or(1),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "embedding" => LayerKind::Embedding {
            vocab_size: o.get("vocab_size").and_then(JsonVal::as_usize).unwrap_or(1),
            embed_dim: o.get("embed_dim").and_then(JsonVal::as_usize).unwrap_or(1),
        },
        "rmsnorm" => LayerKind::RmsNorm {
            dim: o.get("dim").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-6),
        },
        "layernorm" => LayerKind::LayerNorm {
            dim: o.get("dim").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-5),
            elementwise_affine: o
                .get("elementwise_affine")
                .and_then(JsonVal::as_bool)
                .unwrap_or(true),
        },
        "groupnorm" => LayerKind::GroupNorm {
            num_groups: o.get("num_groups").and_then(JsonVal::as_usize).unwrap_or(1),
            num_channels: o.get("num_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            eps: o.get("eps").and_then(JsonVal::as_f64).unwrap_or(1e-5),
        },
        "conv2d" => LayerKind::Conv2d {
            in_channels: o.get("in_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            out_channels: o.get("out_channels").and_then(JsonVal::as_usize).unwrap_or(1),
            kernel_h: o.get("kernel_h").and_then(JsonVal::as_usize).unwrap_or(3),
            kernel_w: o.get("kernel_w").and_then(JsonVal::as_usize).unwrap_or(3),
            stride_h: o.get("stride_h").and_then(JsonVal::as_usize).unwrap_or(1),
            stride_w: o.get("stride_w").and_then(JsonVal::as_usize).unwrap_or(1),
            pad_h: o.get("pad_h").and_then(JsonVal::as_usize).unwrap_or(0),
            pad_w: o.get("pad_w").and_then(JsonVal::as_usize).unwrap_or(0),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "mha" => LayerKind::MultiHeadAttention {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            num_kv_heads: o.get("num_kv_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            head_dim: o.get("head_dim").and_then(JsonVal::as_usize).unwrap_or(16),
            rope_theta: o.get("rope_theta").and_then(JsonVal::as_f64).unwrap_or(10000.0),
            causal: o.get("causal").and_then(JsonVal::as_bool).unwrap_or(true),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "mla" => LayerKind::MlaAttention {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            kv_lora_rank: o.get("kv_lora_rank").and_then(JsonVal::as_usize).unwrap_or(16),
            q_lora_rank: o.get("q_lora_rank").and_then(JsonVal::as_usize).unwrap_or(16),
            rope_head_dim: o.get("rope_head_dim").and_then(JsonVal::as_usize).unwrap_or(16),
        },
        "swiglu_mlp" => LayerKind::SwiGluMlp {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "gelu_mlp" => LayerKind::GeluMlp {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            bias: o.get("bias").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "moe" => LayerKind::MoeBlock {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            num_experts: o.get("num_experts").and_then(JsonVal::as_usize).unwrap_or(4),
            top_k: o.get("top_k").and_then(JsonVal::as_usize).unwrap_or(2),
        },
        "ssm_mamba" => LayerKind::SsmMamba {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            state_size: o.get("state_size").and_then(JsonVal::as_usize).unwrap_or(16),
            conv_kernel: o.get("conv_kernel").and_then(JsonVal::as_usize).unwrap_or(4),
        },
        "transformer_block" => LayerKind::TransformerBlock {
            hidden_size: o.get("hidden_size").and_then(JsonVal::as_usize).unwrap_or(64),
            num_heads: o.get("num_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            num_kv_heads: o.get("num_kv_heads").and_then(JsonVal::as_usize).unwrap_or(4),
            intermediate_size: o
                .get("intermediate_size")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128),
            rms_norm_eps: o.get("rms_norm_eps").and_then(JsonVal::as_f64).unwrap_or(1e-6),
            rope_theta: o.get("rope_theta").and_then(JsonVal::as_f64).unwrap_or(10000.0),
            pre_norm: o.get("pre_norm").and_then(JsonVal::as_bool).unwrap_or(true),
            swiglu: o.get("swiglu").and_then(JsonVal::as_bool).unwrap_or(true),
        },
        "dropout" => LayerKind::Dropout {
            p: o.get("p").and_then(JsonVal::as_f64).unwrap_or(0.0),
        },
        _ => {
            let mut attrs = BTreeMap::new();
            if let Some(am) = o.get("attrs").and_then(JsonVal::as_obj) {
                for (k, av) in am {
                    if let Some(sv) = av.as_str() {
                        attrs.insert(k.clone(), sv.to_owned());
                    }
                }
            }
            LayerKind::Custom {
                op_name: o
                    .get("op_name")
                    .and_then(JsonVal::as_str)
                    .unwrap_or(kind_s)
                    .to_owned(),
                attrs,
            }
        }
    };
    Ok(LayerSpec { name, kind })
}

fn parse_node(v: &JsonVal) -> TranslateResult<IrNode> {
    let o = v
        .as_obj()
        .ok_or_else(|| TranslateError::ParseError("node must be object".to_owned()))?;
    let id = o.get("id").and_then(JsonVal::as_str).unwrap_or("n").to_owned();
    let inputs = o
        .get("inputs")
        .and_then(JsonVal::as_arr)
        .map(|a| a.iter().filter_map(JsonVal::as_str).map(ToOwned::to_owned).collect())
        .unwrap_or_default();
    let output_shape = parse_i64_vec(o.get("output_shape"));
    let output_dtype = o
        .get("output_dtype")
        .and_then(JsonVal::as_str)
        .map(CanonicalDType::parse)
        .unwrap_or(CanonicalDType::F32);
    let mask_safe = o.get("mask_safe").and_then(JsonVal::as_bool).unwrap_or(false);
    let op_s = o.get("op").and_then(JsonVal::as_str).unwrap_or("custom");
    let op = match op_s {
        "call_layer" => GraphOp::CallLayer {
            layer_name: o
                .get("layer_name")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_owned(),
        },
        "add" => GraphOp::Add,
        "sub" => GraphOp::Sub,
        "mul" => GraphOp::Mul,
        "matmul" => GraphOp::MatMul {
            transpose_b: o.get("transpose_b").and_then(JsonVal::as_bool).unwrap_or(false),
        },
        "scale" => GraphOp::Scale {
            factor: o.get("factor").and_then(JsonVal::as_f64).unwrap_or(1.0),
        },
        "silu" => GraphOp::Silu,
        "gelu" => GraphOp::Gelu,
        "relu" => GraphOp::Relu,
        "tanh" => GraphOp::Tanh,
        "sigmoid" => GraphOp::Sigmoid,
        "softmax" => GraphOp::Softmax {
            dim: o.get("dim").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "log_softmax" => GraphOp::LogSoftmax {
            dim: o.get("dim").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "reshape" => GraphOp::Reshape {
            shape: parse_i64_vec(o.get("shape")),
        },
        "transpose" => GraphOp::Transpose {
            dim0: o.get("dim0").and_then(JsonVal::as_i64).unwrap_or(-2) as i32,
            dim1: o.get("dim1").and_then(JsonVal::as_i64).unwrap_or(-1) as i32,
        },
        "causal_mask" => GraphOp::CausalMask,
        "residual_add" => GraphOp::ResidualAdd,
        "random_normal" => GraphOp::RandomNormal {
            prng_key: o
                .get("prng_key")
                .and_then(JsonVal::as_str)
                .unwrap_or("synop_prng_0")
                .to_owned(),
            shape: parse_i64_vec(o.get("shape")),
        },
        "inplace_flagged" => GraphOp::InPlaceFlagged {
            original_op: o
                .get("original_op")
                .and_then(JsonVal::as_str)
                .unwrap_or("add_")
                .to_owned(),
        },
        _ => {
            let mut attrs = BTreeMap::new();
            if let Some(am) = o.get("attrs").and_then(JsonVal::as_obj) {
                for (k, av) in am {
                    if let Some(sv) = av.as_str() {
                        attrs.insert(k.clone(), sv.to_owned());
                    }
                }
            }
            GraphOp::CustomOp {
                name: o.get("name").and_then(JsonVal::as_str).unwrap_or(op_s).to_owned(),
                attrs,
            }
        }
    };
    Ok(IrNode {
        id,
        op,
        inputs,
        output_shape,
        output_dtype,
        mask_safe,
    })
}
