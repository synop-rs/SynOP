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
