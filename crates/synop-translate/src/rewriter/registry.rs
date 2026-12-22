use crate::ir::FrameworkDialect;

use super::types::{
    CanonicalOpKey, DialectPreamble, KwargProjection, RewriteRegistry, TargetRewriteRule,
};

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
