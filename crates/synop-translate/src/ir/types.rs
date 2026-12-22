use core::fmt;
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
}
