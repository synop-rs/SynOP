//! SynOP Central Hub Surgical Source-to-Source Rewrite Registry (`RewriteRegistry`).
//!
//! Single Source of Truth (SSOT) for hybrid source rewriting when a user model contains
//! complex dynamic control flow (`if`, `for`, `while`, KV-cache branching, MoE routing,
//! tuple/dict returns) that should be preserved structurally rather than flattened into
//! a static graph.
//!
//! Strictly enforces the Hub-and-Spoke architecture (`N -> SynOP CanonicalOpKey -> N`):
//! every source framework symbol and keyword argument is first normalized into a
//! canonical SynOP key, then projected to any of the 7 target dialects.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()` in production paths.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::FrameworkDialect;

/// Canonical SynOP operation/layer/idiom key at the center of the Hub-and-Spoke rewriter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CanonicalOpKey {
    // Layers / Containers
    LayerLinear,
    LayerEmbedding,
    LayerRmsNorm,
    LayerLayerNorm,
    LayerGroupNorm,
    LayerConv2d,
    LayerDropout,
    LayerMultiHeadAttention,
    LayerModuleList,
    LayerSequential,
    // Activations
    OpSilu,
    OpGelu,
    OpRelu,
    OpTanh,
    OpSigmoid,
    OpSoftmax,
    OpLogSoftmax,
    // Arithmetic & Elementwise Math
    OpAdd,
    OpSub,
    OpMul,
    OpMatMul,
    OpSqrt,
    OpRsqrt,
    OpExp,
    OpLog,
    OpAbs,
    OpWhere,
    OpClip,
    // Reductions
    OpSum,
    OpMean,
    OpMax,
    OpArgmax,
    // Shape & Tensor Construction
    OpConcat,
    OpStack,
    OpReshape,
    OpTranspose,
    OpPermute,
    OpSqueeze,
    OpUnsqueeze,
    OpZeros,
    OpOnes,
    OpFull,
    OpArange,
    OpZerosLike,
    OpOnesLike,
    // Attention / Contraction
    OpSdpa,
    OpEinsum,
    // Stateful RNG (lifted to deterministic Philox / PRNGKey)
    OpRandn,
    OpRandnLike,
    OpRand,
    // In-place mutations (purified to pure SSA even inside control-flow loops)
    InPlaceAdd,
    InPlaceSub,
    InPlaceMul,
    InPlaceRelu,
    InPlaceSilu,
    InPlaceGelu,
    InPlaceTanh,
    InPlaceSigmoid,
}

/// Complete list of all canonical rewrite keys registered in the SynOP hub.
pub const ALL_CANONICAL_REWRITE_OPS: &[CanonicalOpKey] = &[
    CanonicalOpKey::LayerLinear,
    CanonicalOpKey::LayerEmbedding,
    CanonicalOpKey::LayerRmsNorm,
    CanonicalOpKey::LayerLayerNorm,
    CanonicalOpKey::LayerGroupNorm,
    CanonicalOpKey::LayerConv2d,
    CanonicalOpKey::LayerDropout,
    CanonicalOpKey::LayerMultiHeadAttention,
    CanonicalOpKey::LayerModuleList,
    CanonicalOpKey::LayerSequential,
    CanonicalOpKey::OpSilu,
    CanonicalOpKey::OpGelu,
    CanonicalOpKey::OpRelu,
    CanonicalOpKey::OpTanh,
    CanonicalOpKey::OpSigmoid,
    CanonicalOpKey::OpSoftmax,
    CanonicalOpKey::OpLogSoftmax,
    CanonicalOpKey::OpAdd,
    CanonicalOpKey::OpSub,
    CanonicalOpKey::OpMul,
    CanonicalOpKey::OpMatMul,
    CanonicalOpKey::OpSqrt,
    CanonicalOpKey::OpRsqrt,
    CanonicalOpKey::OpExp,
    CanonicalOpKey::OpLog,
    CanonicalOpKey::OpAbs,
    CanonicalOpKey::OpWhere,
    CanonicalOpKey::OpClip,
    CanonicalOpKey::OpSum,
    CanonicalOpKey::OpMean,
    CanonicalOpKey::OpMax,
    CanonicalOpKey::OpArgmax,
    CanonicalOpKey::OpConcat,
    CanonicalOpKey::OpStack,
    CanonicalOpKey::OpReshape,
    CanonicalOpKey::OpTranspose,
    CanonicalOpKey::OpPermute,
    CanonicalOpKey::OpSqueeze,
    CanonicalOpKey::OpUnsqueeze,
    CanonicalOpKey::OpZeros,
    CanonicalOpKey::OpOnes,
    CanonicalOpKey::OpFull,
    CanonicalOpKey::OpArange,
    CanonicalOpKey::OpZerosLike,
    CanonicalOpKey::OpOnesLike,
    CanonicalOpKey::OpSdpa,
    CanonicalOpKey::OpEinsum,
    CanonicalOpKey::OpRandn,
    CanonicalOpKey::OpRandnLike,
    CanonicalOpKey::OpRand,
    CanonicalOpKey::InPlaceAdd,
    CanonicalOpKey::InPlaceSub,
    CanonicalOpKey::InPlaceMul,
    CanonicalOpKey::InPlaceRelu,
    CanonicalOpKey::InPlaceSilu,
    CanonicalOpKey::InPlaceGelu,
    CanonicalOpKey::InPlaceTanh,
    CanonicalOpKey::InPlaceSigmoid,
];

impl CanonicalOpKey {
    /// Stable canonical hub identifier string (`synop::<category>::<name>`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LayerLinear => "synop::layer::linear",
            Self::LayerEmbedding => "synop::layer::embedding",
            Self::LayerRmsNorm => "synop::layer::rmsnorm",
            Self::LayerLayerNorm => "synop::layer::layernorm",
            Self::LayerGroupNorm => "synop::layer::groupnorm",
            Self::LayerConv2d => "synop::layer::conv2d",
            Self::LayerDropout => "synop::layer::dropout",
            Self::LayerMultiHeadAttention => "synop::layer::mha",
            Self::LayerModuleList => "synop::layer::module_list",
            Self::LayerSequential => "synop::layer::sequential",
            Self::OpSilu => "synop::op::silu",
            Self::OpGelu => "synop::op::gelu",
            Self::OpRelu => "synop::op::relu",
            Self::OpTanh => "synop::op::tanh",
            Self::OpSigmoid => "synop::op::sigmoid",
            Self::OpSoftmax => "synop::op::softmax",
            Self::OpLogSoftmax => "synop::op::log_softmax",
            Self::OpAdd => "synop::op::add",
            Self::OpSub => "synop::op::sub",
            Self::OpMul => "synop::op::mul",
            Self::OpMatMul => "synop::op::matmul",
            Self::OpSqrt => "synop::op::sqrt",
            Self::OpRsqrt => "synop::op::rsqrt",
            Self::OpExp => "synop::op::exp",
            Self::OpLog => "synop::op::log",
            Self::OpAbs => "synop::op::abs",
            Self::OpWhere => "synop::op::where",
            Self::OpClip => "synop::op::clip",
            Self::OpSum => "synop::op::sum",
            Self::OpMean => "synop::op::mean",
            Self::OpMax => "synop::op::max",
            Self::OpArgmax => "synop::op::argmax",
            Self::OpConcat => "synop::op::concat",
            Self::OpStack => "synop::op::stack",
            Self::OpReshape => "synop::op::reshape",
            Self::OpTranspose => "synop::op::transpose",
            Self::OpPermute => "synop::op::permute",
            Self::OpSqueeze => "synop::op::squeeze",
            Self::OpUnsqueeze => "synop::op::unsqueeze",
            Self::OpZeros => "synop::op::zeros",
            Self::OpOnes => "synop::op::ones",
            Self::OpFull => "synop::op::full",
            Self::OpArange => "synop::op::arange",
            Self::OpZerosLike => "synop::op::zeros_like",
            Self::OpOnesLike => "synop::op::ones_like",
            Self::OpSdpa => "synop::op::sdpa",
            Self::OpEinsum => "synop::op::einsum",
            Self::OpRandn => "synop::rng::randn",
            Self::OpRandnLike => "synop::rng::randn_like",
            Self::OpRand => "synop::rng::rand",
            Self::InPlaceAdd => "synop::inplace::add",
            Self::InPlaceSub => "synop::inplace::sub",
            Self::InPlaceMul => "synop::inplace::mul",
            Self::InPlaceRelu => "synop::inplace::relu",
            Self::InPlaceSilu => "synop::inplace::silu",
            Self::InPlaceGelu => "synop::inplace::gelu",
            Self::InPlaceTanh => "synop::inplace::tanh",
            Self::InPlaceSigmoid => "synop::inplace::sigmoid",
        }
    }

    /// Parses a canonical hub key string back into [`CanonicalOpKey`].
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        ALL_CANONICAL_REWRITE_OPS
            .iter()
            .copied()
            .find(|k| k.as_str() == trimmed)
    }

    /// Returns `true` if this key represents an in-place mutation purified by the hub.
    pub fn is_inplace(self) -> bool {
        matches!(
            self,
            Self::InPlaceAdd
                | Self::InPlaceSub
                | Self::InPlaceMul
                | Self::InPlaceRelu
                | Self::InPlaceSilu
                | Self::InPlaceGelu
                | Self::InPlaceTanh
                | Self::InPlaceSigmoid
        )
    }

    /// Returns the pure SSA counterpart for an in-place key (or `self` if already pure).
    pub fn purified(self) -> Self {
        match self {
            Self::InPlaceAdd => Self::OpAdd,
            Self::InPlaceSub => Self::OpSub,
            Self::InPlaceMul => Self::OpMul,
            Self::InPlaceRelu => Self::OpRelu,
            Self::InPlaceSilu => Self::OpSilu,
            Self::InPlaceGelu => Self::OpGelu,
            Self::InPlaceTanh => Self::OpTanh,
            Self::InPlaceSigmoid => Self::OpSigmoid,
            other => other,
        }
    }

    /// Returns `true` if this key requires lifting stateful RNG to an explicit PRNG key.
    pub fn is_rng(self) -> bool {
        matches!(self, Self::OpRandn | Self::OpRandnLike | Self::OpRand)
    }

    /// Returns `true` if this key constructs a module/layer rather than a tensor op.
    pub fn is_layer(self) -> bool {
        matches!(
            self,
            Self::LayerLinear
                | Self::LayerEmbedding
                | Self::LayerRmsNorm
                | Self::LayerLayerNorm
                | Self::LayerGroupNorm
                | Self::LayerConv2d
                | Self::LayerDropout
                | Self::LayerMultiHeadAttention
                | Self::LayerModuleList
                | Self::LayerSequential
        )
    }
}

/// Call emission style instructing the AST rewriter how to shape the rewritten call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallStyle {
    Function,
    Constructor,
    BinaryInfix,
    SynopActivation,
    RngSplit,
    ContainerList,
}

impl CallStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Constructor => "constructor",
            Self::BinaryInfix => "binary_infix",
            Self::SynopActivation => "synop_activation",
            Self::RngSplit => "rng_split",
            Self::ContainerList => "container_list",
        }
    }
}

/// Complete target-side projection rule emitted by the SynOP Central Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetRewriteRule {
    pub canonical_op: CanonicalOpKey,
    pub purified_op: CanonicalOpKey,
    pub target_dialect: FrameworkDialect,
    pub target_expr: String,
    pub call_style: CallStyle,
    /// Optional literal argument (e.g. `"silu"` for `sc.activation(x, "silu")`, `"+"` for infix).
    pub style_tag: Option<String>,
    /// Extra keyword arguments to inject (e.g. `approximate="tanh"`, `rngs=rngs`).
    pub extra_kwargs: BTreeMap<String, String>,
    pub purifies_inplace: bool,
    pub requires_rng_key: bool,
    pub note: Option<String>,
}

/// Result of projecting a keyword argument through the SynOP hub (`source_kw -> canonical_kw -> target_kw`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KwargProjection {
    pub source_kwarg: String,
    pub canonical_kwarg: String,
    pub target_kwarg: Option<String>,
    pub dropped: bool,
}

/// Dialect preamble metadata supplied by the hub to the surgical source rewriter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectPreamble {
    pub dialect: FrameworkDialect,
    pub imports: Vec<String>,
    pub base_class: String,
    pub forward_method: String,
    pub init_method: String,
    pub needs_rngs_in_init: bool,
    pub jax_jit_sensitive: bool,
}

/// Central Hub Rewrite Registry: `source -> CanonicalOpKey -> target`.
pub struct RewriteRegistry;

impl RewriteRegistry {
    /// Returns target dialect imports, base class, and method naming conventions.
    pub fn preamble(target: FrameworkDialect) -> DialectPreamble {
        match target {
            FrameworkDialect::PyTorch => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import torch".to_owned(),
                    "import torch.nn as nn".to_owned(),
                    "import torch.nn.functional as F".to_owned(),
                ],
                base_class: "nn.Module".to_owned(),
                forward_method: "forward".to_owned(),
                init_method: "__init__".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: false,
            },
            FrameworkDialect::HuggingFace => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import torch".to_owned(),
                    "import torch.nn as nn".to_owned(),
                    "import torch.nn.functional as F".to_owned(),
                    "from transformers import PretrainedConfig, PreTrainedModel".to_owned(),
                ],
                base_class: "PreTrainedModel".to_owned(),
                forward_method: "forward".to_owned(),
                init_method: "__init__".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: false,
            },
            FrameworkDialect::SynopPython => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import synop".to_owned(),
                    "import synop.nn as snn".to_owned(),
                    "import synop.compute as sc".to_owned(),
                ],
                base_class: "".to_owned(),
                forward_method: "__call__".to_owned(),
                init_method: "__init__".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: false,
            },
            FrameworkDialect::JaxFlaxLinen => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import jax".to_owned(),
                    "import jax.nn as jnn".to_owned(),
                    "import jax.numpy as jnp".to_owned(),
                    "import flax.linen as nn".to_owned(),
                ],
                base_class: "nn.Module".to_owned(),
                forward_method: "__call__".to_owned(),
                init_method: "setup".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: true,
            },
            FrameworkDialect::JaxFlaxNnx => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import jax".to_owned(),
                    "import jax.nn as jnn".to_owned(),
                    "import jax.numpy as jnp".to_owned(),
                    "from flax import nnx".to_owned(),
                ],
                base_class: "nnx.Module".to_owned(),
                forward_method: "__call__".to_owned(),
                init_method: "__init__".to_owned(),
                needs_rngs_in_init: true,
                jax_jit_sensitive: true,
            },
            FrameworkDialect::JaxPure => DialectPreamble {
                dialect: target,
                imports: vec![
                    "import jax".to_owned(),
                    "import jax.nn as jnn".to_owned(),
                    "import jax.numpy as jnp".to_owned(),
                ],
                base_class: "".to_owned(),
                forward_method: "__call__".to_owned(),
                init_method: "__init__".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: true,
            },
            FrameworkDialect::SynopRust => DialectPreamble {
                dialect: target,
                imports: vec![
                    "use synop_compute as sc;".to_owned(),
                    "use synop_nn as snn;".to_owned(),
                ],
                base_class: "".to_owned(),
                forward_method: "forward".to_owned(),
                init_method: "new".to_owned(),
                needs_rngs_in_init: false,
                jax_jit_sensitive: false,
            },
        }
    }

    /// Resolves a source framework symbol (module class, functional op, or tensor method)
    /// into the mandatory SynOP Central Hub [`CanonicalOpKey`].
    pub fn resolve_source_symbol(
        _source: FrameworkDialect,
        symbol: &str,
    ) -> Option<CanonicalOpKey> {
        let trimmed = symbol.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Check exact canonical key first
        if let Some(exact) = CanonicalOpKey::parse(trimmed) {
            return Some(exact);
        }

        let short = trimmed.rsplit('.').next().unwrap_or(trimmed);
        match short {
            // Layers & Containers
            "Linear" | "Dense" => Some(CanonicalOpKey::LayerLinear),
            "Embedding" | "Embed" => Some(CanonicalOpKey::LayerEmbedding),
            "RMSNorm" | "RmsNorm" | "SynopRmsNorm" => Some(CanonicalOpKey::LayerRmsNorm),
            "LayerNorm" => Some(CanonicalOpKey::LayerLayerNorm),
            "GroupNorm" => Some(CanonicalOpKey::LayerGroupNorm),
            "Conv2d" | "Conv" => Some(CanonicalOpKey::LayerConv2d),
            "Dropout" => Some(CanonicalOpKey::LayerDropout),
            "MultiheadAttention" | "MultiHeadAttention" | "SynopMultiHeadAttention" => {
                Some(CanonicalOpKey::LayerMultiHeadAttention)
            }
            "ModuleList" => Some(CanonicalOpKey::LayerModuleList),
            "Sequential" => Some(CanonicalOpKey::LayerSequential),

            // In-place methods / ops
            "add_" | "+=" => Some(CanonicalOpKey::InPlaceAdd),
            "sub_" | "-=" => Some(CanonicalOpKey::InPlaceSub),
            "mul_" | "*=" => Some(CanonicalOpKey::InPlaceMul),
            "relu_" => Some(CanonicalOpKey::InPlaceRelu),
            "silu_" => Some(CanonicalOpKey::InPlaceSilu),
            "gelu_" => Some(CanonicalOpKey::InPlaceGelu),
            "tanh_" => Some(CanonicalOpKey::InPlaceTanh),
            "sigmoid_" => Some(CanonicalOpKey::InPlaceSigmoid),

            // Activations
            "silu" | "swish" => Some(CanonicalOpKey::OpSilu),
            "gelu" => Some(CanonicalOpKey::OpGelu),
            "relu" => Some(CanonicalOpKey::OpRelu),
            "tanh" => Some(CanonicalOpKey::OpTanh),
            "sigmoid" => Some(CanonicalOpKey::OpSigmoid),
            "softmax" => Some(CanonicalOpKey::OpSoftmax),
            "log_softmax" => Some(CanonicalOpKey::OpLogSoftmax),

            // Elementwise & matmul
            "add" => Some(CanonicalOpKey::OpAdd),
            "sub" | "subtract" => Some(CanonicalOpKey::OpSub),
            "mul" | "multiply" => Some(CanonicalOpKey::OpMul),
            "matmul" | "bmm" => Some(CanonicalOpKey::OpMatMul),
            "sqrt" => Some(CanonicalOpKey::OpSqrt),
            "rsqrt" => Some(CanonicalOpKey::OpRsqrt),
            "exp" => Some(CanonicalOpKey::OpExp),
            "log" => Some(CanonicalOpKey::OpLog),
            "abs" => Some(CanonicalOpKey::OpAbs),
            "where" | "where_select" => Some(CanonicalOpKey::OpWhere),
            "clamp" | "clip" => Some(CanonicalOpKey::OpClip),

            // Reductions
            "sum" | "sum_dim" | "reduce_sum" => Some(CanonicalOpKey::OpSum),
            "mean" | "mean_dim" | "reduce_mean" => Some(CanonicalOpKey::OpMean),
            "max" | "amax" | "max_min_dim" | "reduce_max" => Some(CanonicalOpKey::OpMax),
            "argmax" | "argmax_dim" => Some(CanonicalOpKey::OpArgmax),

            // Shape & Tensor construction
            "cat" | "cat_dim" | "concat" | "concatenate" => Some(CanonicalOpKey::OpConcat),
            "stack" | "stack_dim" => Some(CanonicalOpKey::OpStack),
            "reshape" | "view" => Some(CanonicalOpKey::OpReshape),
            "transpose" | "swapaxes" => Some(CanonicalOpKey::OpTranspose),
            "permute" | "permute_nd" => Some(CanonicalOpKey::OpPermute),
            "squeeze" => Some(CanonicalOpKey::OpSqueeze),
            "unsqueeze" | "expand_dims" => Some(CanonicalOpKey::OpUnsqueeze),
            "zeros" => Some(CanonicalOpKey::OpZeros),
            "ones" => Some(CanonicalOpKey::OpOnes),
            "full" => Some(CanonicalOpKey::OpFull),
            "arange" => Some(CanonicalOpKey::OpArange),
            "zeros_like" => Some(CanonicalOpKey::OpZerosLike),
            "ones_like" => Some(CanonicalOpKey::OpOnesLike),

            // Attention / einsum
            "scaled_dot_product_attention" | "sdpa" => Some(CanonicalOpKey::OpSdpa),
            "einsum" => Some(CanonicalOpKey::OpEinsum),

            // Stateful RNG
            "randn" | "normal" | "randn_philox" => Some(CanonicalOpKey::OpRandn),
            "randn_like" => Some(CanonicalOpKey::OpRandnLike),
            "rand" | "uniform" | "rand_uniform_philox" => Some(CanonicalOpKey::OpRand),

            _ => None,
        }
    }

    /// Projects a canonical SynOP key to its target framework expression & rewrite rule.
    pub fn project_target_rule(
        canonical_op: CanonicalOpKey,
        target: FrameworkDialect,
    ) -> TargetRewriteRule {
        let purifies_inplace = canonical_op.is_inplace();
        let purified = canonical_op.purified();
        let requires_rng_key = purified.is_rng();
        let mut extra_kwargs = BTreeMap::new();
        let mut style_tag: Option<String> = None;
        let mut note: Option<String> = None;

        let is_torch_like = matches!(
            target,
            FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace
        );
        let is_jax_like = matches!(
            target,
            FrameworkDialect::JaxFlaxLinen
                | FrameworkDialect::JaxFlaxNnx
                | FrameworkDialect::JaxPure
        );

        let (target_expr, call_style) = match purified {
            // ---------------- Layers ----------------
            CanonicalOpKey::LayerLinear => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.Linear".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.Linear".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => {
                    note = Some(
                        "Flax Linen Dense infers in_features dynamically; first positional in_features dropped".to_owned(),
                    );
                    ("nn.Dense".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.Linear".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_linear".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::Linear::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerEmbedding => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.Embedding".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.Embedding".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => ("nn.Embed".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.Embed".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_embed".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::Embedding::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerRmsNorm => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.RMSNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.RmsNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => ("nn.RMSNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.RMSNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_rmsnorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::RmsNorm::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerLayerNorm => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.LayerNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.LayerNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => ("nn.LayerNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.LayerNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_layernorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::LayerNorm::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerGroupNorm => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.GroupNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.GroupNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => ("nn.GroupNorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.GroupNorm".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_groupnorm".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::GroupNorm::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerConv2d => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.Conv2d".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.Conv2d".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => {
                    note = Some("Conv2d weights transpose OIHW -> HWIO via WeightTranslator".to_owned());
                    ("nn.Conv".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    note = Some("Conv2d weights transpose OIHW -> HWIO via WeightTranslator".to_owned());
                    ("nnx.Conv".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("jax.lax.conv_general_dilated".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("snn::Conv2d::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerDropout => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.Dropout".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => ("snn.Dropout".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxLinen => ("nn.Dropout".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.Dropout".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_dropout".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("snn::Dropout::new".to_owned(), CallStyle::Constructor),
            },
            CanonicalOpKey::LayerMultiHeadAttention => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.MultiheadAttention".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::SynopPython => {
                    ("snn.MultiHeadAttention".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxLinen => {
                    ("nn.MultiHeadDotProductAttention".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxNnx => {
                    extra_kwargs.insert("rngs".to_owned(), "rngs".to_owned());
                    ("nnx.MultiHeadAttention".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxPure => ("_synop_pure_mha".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => {
                    ("snn::MultiHeadAttention::new".to_owned(), CallStyle::Constructor)
                }
            },
            CanonicalOpKey::LayerModuleList => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.ModuleList".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxNnx => ("nnx.List".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopRust => ("Vec::from".to_owned(), CallStyle::ContainerList),
                _ => ("list".to_owned(), CallStyle::ContainerList),
            },
            CanonicalOpKey::LayerSequential => match target {
                FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace => {
                    ("nn.Sequential".to_owned(), CallStyle::Constructor)
                }
                FrameworkDialect::JaxFlaxLinen => ("nn.Sequential".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxFlaxNnx => ("nnx.Sequential".to_owned(), CallStyle::Constructor),
                FrameworkDialect::SynopPython => ("snn.Sequential".to_owned(), CallStyle::Constructor),
                FrameworkDialect::JaxPure => ("list".to_owned(), CallStyle::ContainerList),
                FrameworkDialect::SynopRust => ("snn::Sequential::new".to_owned(), CallStyle::Constructor),
            },

            // ---------------- Activations ----------------
            CanonicalOpKey::OpSilu => match target {
                _ if is_torch_like => ("F.silu".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnn.silu".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => {
                    style_tag = Some("silu".to_owned());
                    ("sc.activation".to_owned(), CallStyle::SynopActivation)
                }
                FrameworkDialect::SynopRust => ("sc::silu".to_owned(), CallStyle::Function),
                _ => ("F.silu".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpGelu => match target {
                _ if is_torch_like => {
                    extra_kwargs.insert("approximate".to_owned(), "\"tanh\"".to_owned());
                    ("F.gelu".to_owned(), CallStyle::Function)
                }
                _ if is_jax_like => ("jnn.gelu".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => {
                    style_tag = Some("gelu".to_owned());
                    ("sc.activation".to_owned(), CallStyle::SynopActivation)
                }
                FrameworkDialect::SynopRust => ("sc::gelu".to_owned(), CallStyle::Function),
                _ => ("F.gelu".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpRelu => match target {
                _ if is_torch_like => ("F.relu".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnn.relu".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => {
                    style_tag = Some("relu".to_owned());
                    ("sc.activation".to_owned(), CallStyle::SynopActivation)
                }
                FrameworkDialect::SynopRust => ("sc::relu".to_owned(), CallStyle::Function),
                _ => ("F.relu".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpTanh => match target {
                _ if is_torch_like => ("torch.tanh".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.tanh".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => {
                    style_tag = Some("tanh".to_owned());
                    ("sc.activation".to_owned(), CallStyle::SynopActivation)
                }
                FrameworkDialect::SynopRust => ("sc::tanh".to_owned(), CallStyle::Function),
                _ => ("torch.tanh".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpSigmoid => match target {
                _ if is_torch_like => ("torch.sigmoid".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnn.sigmoid".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => {
                    style_tag = Some("sigmoid".to_owned());
                    ("sc.activation".to_owned(), CallStyle::SynopActivation)
                }
                FrameworkDialect::SynopRust => ("sc::sigmoid".to_owned(), CallStyle::Function),
                _ => ("torch.sigmoid".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpSoftmax => match target {
                _ if is_torch_like => ("F.softmax".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnn.softmax".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.softmax".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::softmax".to_owned(), CallStyle::Function),
                _ => ("F.softmax".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpLogSoftmax => match target {
                _ if is_torch_like => ("F.log_softmax".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnn.log_softmax".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.log_softmax".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::log_softmax".to_owned(), CallStyle::Function),
                _ => ("F.log_softmax".to_owned(), CallStyle::Function),
            },

            // ---------------- Arithmetic ----------------
            CanonicalOpKey::OpAdd => {
                if target == FrameworkDialect::SynopPython {
                    ("sc.add".to_owned(), CallStyle::Function)
                } else if target == FrameworkDialect::SynopRust {
                    ("sc::add".to_owned(), CallStyle::Function)
                } else {
                    style_tag = Some("+".to_owned());
                    ("+".to_owned(), CallStyle::BinaryInfix)
                }
            }
            CanonicalOpKey::OpSub => {
                if target == FrameworkDialect::SynopPython {
                    ("sc.sub".to_owned(), CallStyle::Function)
                } else if target == FrameworkDialect::SynopRust {
                    ("sc::sub".to_owned(), CallStyle::Function)
                } else {
                    style_tag = Some("-".to_owned());
                    ("-".to_owned(), CallStyle::BinaryInfix)
                }
            }
            CanonicalOpKey::OpMul => {
                if target == FrameworkDialect::SynopPython {
                    ("sc.mul".to_owned(), CallStyle::Function)
                } else if target == FrameworkDialect::SynopRust {
                    ("sc::mul".to_owned(), CallStyle::Function)
                } else {
                    style_tag = Some("*".to_owned());
                    ("*".to_owned(), CallStyle::BinaryInfix)
                }
            }
            CanonicalOpKey::OpMatMul => match target {
                _ if is_torch_like => ("torch.matmul".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.matmul".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.matmul".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::matmul".to_owned(), CallStyle::Function),
                _ => ("torch.matmul".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpSqrt => match target {
                _ if is_torch_like => ("torch.sqrt".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.sqrt".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.sqrt".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::sqrt".to_owned(), CallStyle::Function),
                _ => ("torch.sqrt".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpRsqrt => match target {
                _ if is_torch_like => ("torch.rsqrt".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jax.lax.rsqrt".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.rsqrt".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::rsqrt".to_owned(), CallStyle::Function),
                _ => ("torch.rsqrt".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpExp => match target {
                _ if is_torch_like => ("torch.exp".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.exp".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.exp".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::exp".to_owned(), CallStyle::Function),
                _ => ("torch.exp".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpLog => match target {
                _ if is_torch_like => ("torch.log".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.log".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.log".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::log".to_owned(), CallStyle::Function),
                _ => ("torch.log".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpAbs => match target {
                _ if is_torch_like => ("torch.abs".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.abs".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.abs".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::abs".to_owned(), CallStyle::Function),
                _ => ("torch.abs".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpWhere => match target {
                _ if is_torch_like => ("torch.where".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.where".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.where_select".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::where_select".to_owned(), CallStyle::Function),
                _ => ("torch.where".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpClip => match target {
                _ if is_torch_like => ("torch.clamp".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.clip".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.clamp".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::clamp".to_owned(), CallStyle::Function),
                _ => ("torch.clamp".to_owned(), CallStyle::Function),
            },

            // ---------------- Reductions ----------------
            CanonicalOpKey::OpSum => match target {
                _ if is_torch_like => ("torch.sum".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.sum".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.sum_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::sum_dim".to_owned(), CallStyle::Function),
                _ => ("torch.sum".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpMean => match target {
                _ if is_torch_like => ("torch.mean".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.mean".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.mean_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::mean_dim".to_owned(), CallStyle::Function),
                _ => ("torch.mean".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpMax => match target {
                _ if is_torch_like => ("torch.amax".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.max".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.max_min_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::max_min_dim".to_owned(), CallStyle::Function),
                _ => ("torch.amax".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpArgmax => match target {
                _ if is_torch_like => ("torch.argmax".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.argmax".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.argmax_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::argmax_dim".to_owned(), CallStyle::Function),
                _ => ("torch.argmax".to_owned(), CallStyle::Function),
            },

            // ---------------- Shape & Construction ----------------
            CanonicalOpKey::OpConcat => match target {
                _ if is_torch_like => ("torch.cat".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.concatenate".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.cat_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::cat_dim".to_owned(), CallStyle::Function),
                _ => ("torch.cat".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpStack => match target {
                _ if is_torch_like => ("torch.stack".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.stack".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.stack_dim".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::stack_dim".to_owned(), CallStyle::Function),
                _ => ("torch.stack".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpReshape => match target {
                _ if is_torch_like => ("torch.reshape".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.reshape".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.reshape".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::reshape".to_owned(), CallStyle::Function),
                _ => ("torch.reshape".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpTranspose => match target {
                _ if is_torch_like => ("torch.transpose".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.swapaxes".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.swapaxes".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::swapaxes".to_owned(), CallStyle::Function),
                _ => ("torch.transpose".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpPermute => match target {
                _ if is_torch_like => ("torch.permute".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.transpose".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.permute_nd".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::permute_nd".to_owned(), CallStyle::Function),
                _ => ("torch.permute".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpSqueeze => match target {
                _ if is_torch_like => ("torch.squeeze".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.squeeze".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.squeeze".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::squeeze".to_owned(), CallStyle::Function),
                _ => ("torch.squeeze".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpUnsqueeze => match target {
                _ if is_torch_like => ("torch.unsqueeze".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.expand_dims".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.unsqueeze".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::unsqueeze".to_owned(), CallStyle::Function),
                _ => ("torch.unsqueeze".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpZeros => match target {
                _ if is_torch_like => ("torch.zeros".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.zeros".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("synop.Tensor.zeros".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("DenseTensor::zeros".to_owned(), CallStyle::Function),
                _ => ("torch.zeros".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpOnes => match target {
                _ if is_torch_like => ("torch.ones".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.ones".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("synop.Tensor.ones".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("DenseTensor::ones".to_owned(), CallStyle::Function),
                _ => ("torch.ones".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpFull => match target {
                _ if is_torch_like => ("torch.full".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.full".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.full".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::full".to_owned(), CallStyle::Function),
                _ => ("torch.full".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpArange => match target {
                _ if is_torch_like => ("torch.arange".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.arange".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.arange".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::arange".to_owned(), CallStyle::Function),
                _ => ("torch.arange".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpZerosLike => match target {
                _ if is_torch_like => ("torch.zeros_like".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.zeros_like".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.zeros_like".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::zeros_like".to_owned(), CallStyle::Function),
                _ => ("torch.zeros_like".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpOnesLike => match target {
                _ if is_torch_like => ("torch.ones_like".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.ones_like".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.ones_like".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::ones_like".to_owned(), CallStyle::Function),
                _ => ("torch.ones_like".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpSdpa => match target {
                _ if is_torch_like => (
                    "F.scaled_dot_product_attention".to_owned(),
                    CallStyle::Function,
                ),
                _ if is_jax_like => ("jax.nn.dot_product_attention".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.sdpa".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::sdpa".to_owned(), CallStyle::Function),
                _ => (
                    "F.scaled_dot_product_attention".to_owned(),
                    CallStyle::Function,
                ),
            },
            CanonicalOpKey::OpEinsum => match target {
                _ if is_torch_like => ("torch.einsum".to_owned(), CallStyle::Function),
                _ if is_jax_like => ("jnp.einsum".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopPython => ("sc.einsum".to_owned(), CallStyle::Function),
                FrameworkDialect::SynopRust => ("sc::einsum".to_owned(), CallStyle::Function),
                _ => ("torch.einsum".to_owned(), CallStyle::Function),
            },

            // ---------------- Stateful RNG Lifting ----------------
            CanonicalOpKey::OpRandn => match target {
                _ if is_jax_like => {
                    note = Some("Lifted stateful RNG to deterministic JAX PRNGKey split".to_owned());
                    ("jax.random.normal".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopPython => {
                    note = Some("Lifted stateful RNG to deterministic SynOP PhiloxRng".to_owned());
                    ("sc.randn_philox".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopRust => {
                    note = Some("Lifted stateful RNG to deterministic PhiloxRng".to_owned());
                    ("PhiloxRng::randn".to_owned(), CallStyle::RngSplit)
                }
                _ => ("torch.randn".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpRandnLike => match target {
                _ if is_jax_like => {
                    note = Some("Lifted stateful randn_like to deterministic jax.random.normal(subkey, x.shape)".to_owned());
                    ("jax.random.normal".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopPython => {
                    note = Some("Lifted stateful randn_like to deterministic PhiloxRng".to_owned());
                    ("sc.randn_like".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopRust => ("PhiloxRng::randn_like".to_owned(), CallStyle::RngSplit),
                _ => ("torch.randn_like".to_owned(), CallStyle::Function),
            },
            CanonicalOpKey::OpRand => match target {
                _ if is_jax_like => {
                    note = Some("Lifted stateful uniform RNG to deterministic jax.random.uniform".to_owned());
                    ("jax.random.uniform".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopPython => {
                    note = Some("Lifted stateful uniform RNG to deterministic PhiloxRng".to_owned());
                    ("sc.rand_uniform_philox".to_owned(), CallStyle::RngSplit)
                }
                FrameworkDialect::SynopRust => ("PhiloxRng::uniform".to_owned(), CallStyle::RngSplit),
                _ => ("torch.rand".to_owned(), CallStyle::Function),
            },

            // In-place variants are already normalized via `purified` above.
            CanonicalOpKey::InPlaceAdd
            | CanonicalOpKey::InPlaceSub
            | CanonicalOpKey::InPlaceMul
            | CanonicalOpKey::InPlaceRelu
            | CanonicalOpKey::InPlaceSilu
            | CanonicalOpKey::InPlaceGelu
            | CanonicalOpKey::InPlaceTanh
            | CanonicalOpKey::InPlaceSigmoid => ("/* unreachable */".to_owned(), CallStyle::Function),
        };

        TargetRewriteRule {
            canonical_op,
            purified_op: purified,
            target_dialect: target,
            target_expr,
            call_style,
            style_tag,
            extra_kwargs,
            purifies_inplace,
            requires_rng_key,
            note,
        }
    }

    /// Hub-and-Spoke symbol translation: `source -> SynOP CanonicalOpKey -> target`.
    pub fn translate_symbol(
        source: FrameworkDialect,
        symbol: &str,
        target: FrameworkDialect,
    ) -> Option<TargetRewriteRule> {
        let canonical = Self::resolve_source_symbol(source, symbol)?;
        Some(Self::project_target_rule(canonical, target))
    }

    /// Hub-and-Spoke keyword argument translation: `source_kw -> canonical_kw -> target_kw`.
    pub fn translate_kwarg(
        _source: FrameworkDialect,
        op: CanonicalOpKey,
        kwarg: &str,
        target: FrameworkDialect,
    ) -> KwargProjection {
        let purified = op.purified();
        // Step 1: normalize source kwarg -> SynOP canonical kwarg name
        let canonical_kw = match kwarg {
            "dim" | "axis" => "axis",
            "keepdim" | "keepdims" => "keepdims",
            "bias" | "use_bias" => "use_bias",
            "eps" | "epsilon" => "eps",
            "p" | "rate" => "dropout_p",
            "min" | "a_min" => "min_val",
            "max" | "a_max" => "max_val",
            "in_features" | "in_channels" => "in_features",
            "out_features" | "out_channels" | "features" => "out_features",
            "stride" | "strides" => "strides",
            "is_causal" | "causal" => "causal",
            other => other,
        };

        let is_torch_like = matches!(
            target,
            FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace
        );
        let is_jax_like = matches!(
            target,
            FrameworkDialect::JaxFlaxLinen
                | FrameworkDialect::JaxFlaxNnx
                | FrameworkDialect::JaxPure
        );

        // Step 2: project canonical kwarg -> target dialect kwarg (or drop if incompatible)
        let target_kw: Option<&str> = match canonical_kw {
            "axis" => {
                if is_jax_like {
                    Some("axis")
                } else {
                    Some("dim")
                }
            }
            "keepdims" => {
                if is_torch_like || target == FrameworkDialect::SynopPython {
                    Some("keepdim")
                } else {
                    Some("keepdims")
                }
            }
            "use_bias" => {
                if is_jax_like {
                    Some("use_bias")
                } else {
                    Some("bias")
                }
            }
            "eps" => {
                if is_jax_like {
                    Some("epsilon")
                } else {
                    Some("eps")
                }
            }
            "dropout_p" => {
                if is_jax_like {
                    Some("rate")
                } else {
                    Some("p")
                }
            }
            "min_val" => Some("min"),
            "max_val" => Some("max"),
            "in_features" => match (purified, target) {
                (CanonicalOpKey::LayerLinear, FrameworkDialect::JaxFlaxLinen) => None,
                (CanonicalOpKey::LayerConv2d, FrameworkDialect::JaxFlaxLinen) => None,
                (CanonicalOpKey::LayerConv2d, FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace | FrameworkDialect::SynopPython) => {
                    Some("in_channels")
                }
                _ => Some("in_features"),
            },
            "out_features" => match (purified, target) {
                (CanonicalOpKey::LayerLinear, FrameworkDialect::JaxFlaxLinen) => Some("features"),
                (CanonicalOpKey::LayerConv2d, FrameworkDialect::JaxFlaxLinen) => Some("features"),
                (CanonicalOpKey::LayerConv2d, FrameworkDialect::PyTorch | FrameworkDialect::HuggingFace | FrameworkDialect::SynopPython) => {
                    Some("out_channels")
                }
                _ => Some("out_features"),
            },
            "strides" => {
                if is_jax_like {
                    Some("strides")
                } else {
                    Some("stride")
                }
            }
            "causal" => {
                if is_torch_like {
                    Some("is_causal")
                } else {
                    Some("causal")
                }
            }
            "rngs" => {
                if target == FrameworkDialect::JaxFlaxNnx {
                    Some("rngs")
                } else {
                    None
                }
            }
            "approximate" => {
                if is_torch_like && purified == CanonicalOpKey::OpGelu {
                    Some("approximate")
                } else {
                    None
                }
            }
            other => Some(other),
        };

        KwargProjection {
            source_kwarg: kwarg.to_owned(),
            canonical_kwarg: canonical_kw.to_owned(),
            target_kwarg: target_kw.map(str::to_owned),
            dropped: target_kw.is_none(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_key_roundtrip_all_variants() {
        for &k in ALL_CANONICAL_REWRITE_OPS {
            assert_eq!(CanonicalOpKey::parse(k.as_str()), Some(k));
        }
        assert!(ALL_CANONICAL_REWRITE_OPS.len() >= 50);
    }

    #[test]
    fn pytorch_to_jax_and_synop_via_canonical_hub() {
        let cat_jax = RewriteRegistry::translate_symbol(
            FrameworkDialect::PyTorch,
            "torch.cat",
            FrameworkDialect::JaxFlaxNnx,
        )
        .expect("cat");
        assert_eq!(cat_jax.canonical_op, CanonicalOpKey::OpConcat);
        assert_eq!(cat_jax.target_expr, "jnp.concatenate");

        let kw = RewriteRegistry::translate_kwarg(
            FrameworkDialect::PyTorch,
            CanonicalOpKey::OpConcat,
            "dim",
            FrameworkDialect::JaxFlaxNnx,
        );
        assert_eq!(kw.canonical_kwarg, "axis");
        assert_eq!(kw.target_kwarg.as_deref(), Some("axis"));

        let gelu_pt = RewriteRegistry::translate_symbol(
            FrameworkDialect::JaxFlaxNnx,
            "jax.nn.gelu",
            FrameworkDialect::PyTorch,
        )
        .expect("gelu");
        assert_eq!(gelu_pt.target_expr, "F.gelu");
        assert_eq!(
            gelu_pt.extra_kwargs.get("approximate").map(String::as_str),
            Some("\"tanh\"")
        );

        let silu_synop = RewriteRegistry::translate_symbol(
            FrameworkDialect::PyTorch,
            "F.silu",
            FrameworkDialect::SynopPython,
        )
        .expect("silu");
        assert_eq!(silu_synop.target_expr, "sc.activation");
        assert_eq!(silu_synop.call_style, CallStyle::SynopActivation);
        assert_eq!(silu_synop.style_tag.as_deref(), Some("silu"));
    }

    #[test]
    fn inplace_and_rng_purification_rules() {
        let relu_rule = RewriteRegistry::translate_symbol(
            FrameworkDialect::PyTorch,
            "relu_",
            FrameworkDialect::JaxFlaxLinen,
        )
        .expect("relu_");
        assert!(relu_rule.purifies_inplace);
        assert_eq!(relu_rule.purified_op, CanonicalOpKey::OpRelu);
        assert_eq!(relu_rule.target_expr, "jnn.relu");

        let rng_rule = RewriteRegistry::translate_symbol(
            FrameworkDialect::PyTorch,
            "torch.randn",
            FrameworkDialect::JaxFlaxNnx,
        )
        .expect("randn");
        assert!(rng_rule.requires_rng_key);
        assert_eq!(rng_rule.call_style, CallStyle::RngSplit);
        assert_eq!(rng_rule.target_expr, "jax.random.normal");
    }

    #[test]
    fn flax_linen_drops_in_features_and_maps_bias_and_eps() {
        let in_kw = RewriteRegistry::translate_kwarg(
            FrameworkDialect::PyTorch,
            CanonicalOpKey::LayerLinear,
            "in_features",
            FrameworkDialect::JaxFlaxLinen,
        );
        assert!(in_kw.dropped);

        let bias_kw = RewriteRegistry::translate_kwarg(
            FrameworkDialect::PyTorch,
            CanonicalOpKey::LayerLinear,
            "bias",
            FrameworkDialect::JaxFlaxLinen,
        );
        assert_eq!(bias_kw.target_kwarg.as_deref(), Some("use_bias"));

        let eps_kw = RewriteRegistry::translate_kwarg(
            FrameworkDialect::PyTorch,
            CanonicalOpKey::LayerRmsNorm,
            "eps",
            FrameworkDialect::JaxFlaxNnx,
        );
        assert_eq!(eps_kw.target_kwarg.as_deref(), Some("epsilon"));

        let rngs_drop = RewriteRegistry::translate_kwarg(
            FrameworkDialect::JaxFlaxNnx,
            CanonicalOpKey::LayerLinear,
            "rngs",
            FrameworkDialect::PyTorch,
        );
        assert!(rngs_drop.dropped);
    }
}
