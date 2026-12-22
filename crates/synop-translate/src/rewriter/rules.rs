use std::collections::BTreeMap;

use crate::ir::FrameworkDialect;

use super::types::{CallStyle, CanonicalOpKey, RewriteRegistry, TargetRewriteRule};

impl RewriteRegistry {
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
}
