//! Reverse-mode Automatic Differentiation Tape & VJP Engine (`Tape`, `TrackedTensor`, `GradStore`).
//!
//! Operates directly on device-resident `DenseTensor`s (`CPU` or `CUDA`) with zero host roundtrips
//! during the backward sweep and automatic fan-out gradient accumulation for residual skip paths.

use std::sync::Arc;

use synop_compute::{
    ActivationOp, AelifParams, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
    HashGridConfig, InterpolateMode, LossReduction, PadMode, SurrogateGradKind, UnaryMathOp,
    VoxelRulebook, activation, activation_bwd, adaptive_avg_pool2d, adaptive_avg_pool2d_bwd, add,
    add_bias, aelif_step, aelif_step_bwd, avg_pool2d, avg_pool2d_bwd, batchnorm2d,
    batchnorm2d_bwd, bce_with_logits_fwd_bwd, bias_bwd, binary_broadcast, binary_broadcast_bwd,
    cast_bf16_to_f32, cast_f32_to_bf16, cat_dim, conv1d, conv1d_bwd, conv2d, conv2d_bwd, conv3d,
    conv3d_bwd, conv_transpose2d, conv_transpose2d_bwd, cosine_embedding_loss_fwd_bwd,
    cross_entropy_ex_fwd_bwd, cross_entropy_fwd_bwd, ctc_loss_fwd_bwd, cumsum_dim, deform_conv2d,
    deform_conv2d_bwd, dropout, e3_cg_tp, e3_cg_tp_bwd, embedding, embedding_bwd, gather_dim,
    gaussian_splat_rasterize_bwd, gaussian_splat_rasterize_fwd, gcn_aggregate, gcn_aggregate_bwd,
    geglu, geglu_bwd, grouped_dropout, groupnorm, groupnorm_bwd, hash_grid_encode_bwd,
    hash_grid_encode_fwd, huber_loss_fwd_bwd, index_select, index_select_bwd, interpolate_2d,
    interpolate_2d_bwd, kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm, layernorm_bwd, lif_step,
    lif_step_bwd, log_softmax, log_softmax_bwd, logsumexp_dim, logsumexp_dim_bwd,
    margin_ranking_loss_fwd_bwd, masked_fill, matmul_ex, max_min_dim, max_min_dim_bwd,
    max_pool2d, max_pool2d_bwd, mean_dim, msa2_shared_kv_sparse_attn_bwd,
    msa2_shared_kv_sparse_attn_fwd, mse_loss_fwd_bwd, mul, nerf_volume_render_bwd,
    nerf_volume_render_fwd, nll_loss_fwd_bwd, pad_2d, pad_2d_bwd, permute_nd, prelu, prelu_bwd,
    rmsnorm, rmsnorm_bwd, rnnt_loss_fwd_bwd, rope, rope_bwd, scale_inplace_f32, scatter_add_dim,
    sdpa, sdpa_bwd, slice_dim, slice_dim_bwd, smooth_l1_loss_fwd_bwd, softmax, softmax_bwd,
    sparse_conv3d_rulebook, sparse_conv3d_rulebook_bwd, spectral_conv1d, spectral_conv1d_bwd,
    spectral_conv2d_bwd, spectral_conv2d_fwd, ssm_scan, ssm_scan_bwd, stack_dim, sub, sum_dim,
    sum_mean_dim_bwd, swiglu, swiglu_bwd, topk_dim, transpose_12, tril_triu,
    triplet_margin_loss_fwd_bwd, unary_math, unary_math_bwd, var_dim, var_dim_bwd, where_select,
    where_select_bwd, zero_f32,
};
use synop_dtype::ScalarDType;
use synop_opschema::PrecisionPolicy;

/// Dense topological node index inside a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

/// Differentiable tensor handle recorded on a [`Tape`].
#[derive(Clone)]
pub struct TrackedTensor {
    id: NodeId,
    data: DenseTensor,
    requires_grad: bool,
}

impl TrackedTensor {
    pub const fn id(&self) -> NodeId {
        self.id
    }
    pub fn data(&self) -> &DenseTensor {
        &self.data
    }
    pub const fn requires_grad(&self) -> bool {
        self.requires_grad
    }
}

enum OpRecord {
    Leaf,
    Add {
        a: NodeId,
        b: NodeId,
    },
    Reshape {
        x: NodeId,
        orig_dims: Vec<i64>,
    },
    Transpose12 {
        x: NodeId,
    },
    MatMul {
        a: NodeId,
        b: NodeId,
        a_val: DenseTensor,
        b_val: DenseTensor,
        transpose_b: bool,
    },
    RmsNorm {
        x: NodeId,
        w: NodeId,
        x_val: DenseTensor,
        w_val: DenseTensor,
        rstd: DenseTensor,
    },
    Rope {
        x: NodeId,
        theta: f32,
        pos_offset: usize,
    },
    Softmax {
        x: NodeId,
        y_val: DenseTensor,
    },
    SwiGlu {
        gate: NodeId,
        up: NodeId,
        gate_val: DenseTensor,
        up_val: DenseTensor,
    },
    Sdpa {
        q: NodeId,
        k: NodeId,
        v: NodeId,
        q_val: DenseTensor,
        k_val: DenseTensor,
        v_val: DenseTensor,
        o_val: DenseTensor,
        lse_val: DenseTensor,
        is_causal: bool,
    },
    Msa2SparseAttn {
        q: NodeId,
        kv_shared: NodeId,
        q_val: DenseTensor,
        kv_val: DenseTensor,
        o_val: DenseTensor,
        lse_val: DenseTensor,
        topk_blocks: DenseTensor,
        d_r: usize,
        block_tokens: usize,
    },
    Embedding {
        table: NodeId,
        ids: DenseTensor,
        vocab: usize,
    },
    CrossEntropy {
        logits: NodeId,
        dlogits: DenseTensor,
    },
    Sub {
        a: NodeId,
        b: NodeId,
    },
    Mul {
        a: NodeId,
        b: NodeId,
        a_val: DenseTensor,
        b_val: DenseTensor,
    },
    Scale {
        x: NodeId,
        factor: f32,
    },
    AddBias {
        x: NodeId,
        bias: NodeId,
        axis: usize,
    },
    Activation {
        x: NodeId,
        x_val: DenseTensor,
        op: ActivationOp,
    },
    Dropout {
        x: NodeId,
        p: f32,
        seed: u64,
    },
    LayerNorm {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        mean: DenseTensor,
        rstd: DenseTensor,
    },
    GroupNorm {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        mean: DenseTensor,
        rstd: DenseTensor,
        num_groups: usize,
    },
    BatchNorm2d {
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        x_val: DenseTensor,
        gamma_val: DenseTensor,
        save_mean: DenseTensor,
        save_rstd: DenseTensor,
    },
    Conv2d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    },
    Conv1d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    },
    MaxPool2d {
        x: NodeId,
        argmax: DenseTensor,
        in_dims: Vec<i64>,
    },
    AvgPool2d {
        x: NodeId,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        in_dims: Vec<i64>,
    },
    AdaptiveAvgPool2d {
        x: NodeId,
        in_dims: Vec<i64>,
    },
    GcnAggregate {
        x: NodeId,
        edge_src: DenseTensor,
        edge_dst: DenseTensor,
        edge_weight: DenseTensor,
    },
    LifSpikes {
        x: NodeId,
        v_prev: NodeId,
        v_pre: DenseTensor,
        v_next_id: NodeId,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    },
    LifVNext,
    Conv3d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 3],
        padding: [usize; 3],
    },
    ConvTranspose2d {
        x: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        x_val: DenseTensor,
        w_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    },
    DeformConv2d {
        x: NodeId,
        w: NodeId,
        offset: NodeId,
        mask: NodeId,
        x_val: DenseTensor,
        w_val: DenseTensor,
        offset_val: DenseTensor,
        mask_val: DenseTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    },
    SpectralConv1d {
        x: NodeId,
        w_real: NodeId,
        w_imag: NodeId,
        x_val: DenseTensor,
        wr_val: DenseTensor,
        wi_val: DenseTensor,
    },
    SsmScan {
        x: NodeId,
        a: NodeId,
        b_in: NodeId,
        c_out: NodeId,
        x_val: DenseTensor,
        a_val: DenseTensor,
        b_val: DenseTensor,
        c_val: DenseTensor,
        h_states: DenseTensor,
    },
    TripletLoss {
        a: NodeId,
        p: NodeId,
        n: NodeId,
        da: DenseTensor,
        dp: DenseTensor,
        dn: DenseTensor,
    },
    E3CgTp {
        x: NodeId,
        y_sh: NodeId,
        w: NodeId,
        x_val: DenseTensor,
        y_sh_val: DenseTensor,
        w_val: DenseTensor,
    },
    SparseConv3d {
        feats: NodeId,
        w: NodeId,
        bias: Option<NodeId>,
        feats_val: DenseTensor,
        w_val: DenseTensor,
        rulebook: VoxelRulebook,
    },
    BinaryBroadcast {
        a: NodeId,
        b: NodeId,
        a_val: DenseTensor,
        b_val: DenseTensor,
        op: BinaryBroadcastOp,
    },
    UnaryMath {
        x: NodeId,
        x_val: DenseTensor,
        op: UnaryMathOp,
    },
    WhereSelect {
        x: NodeId,
        y: NodeId,
        mask: DenseTensor,
    },
    MaskedFill {
        x: NodeId,
        mask: DenseTensor,
    },
    TrilTriu {
        x: NodeId,
        diagonal: i32,
        upper: bool,
    },
    SumMeanDim {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        is_mean: bool,
    },
    MaxMinDim {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        indices: DenseTensor,
    },
    VarDim {
        x: NodeId,
        x_val: DenseTensor,
        dim: usize,
        unbiased: bool,
    },
    LogSumExpDim {
        x: NodeId,
        x_val: DenseTensor,
        lse_val: DenseTensor,
        dim: usize,
    },
    CumSumDim {
        x: NodeId,
        dim: usize,
    },
    TopKDim {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        indices: DenseTensor,
    },
    PermuteNd {
        x: NodeId,
        inv_perm: Vec<usize>,
    },
    CatDim {
        inputs: Vec<(NodeId, usize)>,
        dim: usize,
    },
    StackDim {
        inputs: Vec<NodeId>,
        orig_dims: Vec<i64>,
        dim: usize,
    },
    SliceDim {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        start: usize,
        end: usize,
    },
    GatherDim {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        indices: DenseTensor,
    },
    ScatterAddDim {
        src: NodeId,
        dim: usize,
        indices: DenseTensor,
    },
    IndexSelect {
        x: NodeId,
        in_dims: Vec<i64>,
        dim: usize,
        indices: DenseTensor,
    },
    PReLU {
        x: NodeId,
        w: NodeId,
        x_val: DenseTensor,
        w_val: DenseTensor,
    },
    LogSoftmax {
        x: NodeId,
        y_val: DenseTensor,
    },
    GeGlu {
        gate: NodeId,
        up: NodeId,
        gate_val: DenseTensor,
        up_val: DenseTensor,
    },
    PairLoss {
        x1: NodeId,
        x2: NodeId,
        dx1: DenseTensor,
        dx2: DenseTensor,
    },
    Interpolate2d {
        x: NodeId,
        in_dims: Vec<i64>,
        mode: InterpolateMode,
        align_corners: bool,
    },
    Pad2d {
        x: NodeId,
        in_dims: Vec<i64>,
        pad: [usize; 4],
        mode: PadMode,
    },
    GroupedDropout {
        x: NodeId,
        group_size: usize,
        p: f32,
        seed: u64,
    },
    AelifSpikes {
        current: NodeId,
        v_prev: NodeId,
        w_prev: NodeId,
        v_prev_val: DenseTensor,
        v_pre: DenseTensor,
        v_next_id: NodeId,
        w_next_id: NodeId,
        params: AelifParams,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
    },
    AelifStateOut,
    SpectralConv2d {
        x: NodeId,
        w_re: NodeId,
        w_im: NodeId,
        x_val: DenseTensor,
        w_re_val: DenseTensor,
        w_im_val: DenseTensor,
        modes_h: usize,
        modes_w: usize,
    },
    HashGridEncode {
        table: NodeId,
        coords_val: DenseTensor,
        cfg: HashGridConfig,
    },
    GaussianSplatRasterize {
        means2d: NodeId,
        conics: NodeId,
        colors: NodeId,
        opacities: NodeId,
        means2d_val: DenseTensor,
        conics_val: DenseTensor,
        colors_val: DenseTensor,
        opacities_val: DenseTensor,
        bg_rgb: [f32; 3],
        height: usize,
        width: usize,
    },
    NerfVolumeRender {
        sigmas: NodeId,
        rgbs: NodeId,
        sigmas_val: DenseTensor,
        rgbs_val: DenseTensor,
        deltas: Vec<f32>,
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    },
}

struct TapeNode {
    requires_grad: bool,
    op: OpRecord,
}

/// Accumulated reverse-mode gradients indexed by `NodeId`.
pub struct GradStore {
    grads: Vec<Option<DenseTensor>>,
}

impl GradStore {
    pub fn get(&self, t: &TrackedTensor) -> Option<&DenseTensor> {
        self.grads.get(t.id.0).and_then(|g| g.as_ref())
    }

    pub fn get_by_id(&self, id: NodeId) -> Option<&DenseTensor> {
        self.grads.get(id.0).and_then(|g| g.as_ref())
    }

    fn accumulate(
        &mut self,
        ctx: &ComputeContext,
        target: NodeId,
        grad: DenseTensor,
    ) -> ComputeResult<()> {
        match self.grads[target.0].take() {
            Some(existing) => {
                self.grads[target.0] = Some(add(ctx, &existing, &grad)?);
            }
            None => {
                self.grads[target.0] = Some(grad);
            }
        }
        Ok(())
    }
}

/// Dynamic reverse-mode autograd tape bound to a [`ComputeContext`] (CPU or GPU),
/// with optional Automatic Mixed-Precision (`PrecisionPolicy::MixedBf16`).
pub struct Tape {
    ctx: Arc<ComputeContext>,
    precision: PrecisionPolicy,
    nodes: Vec<TapeNode>,
}

impl Tape {
    pub fn new(ctx: Arc<ComputeContext>) -> Self {
        Self::with_precision(ctx, PrecisionPolicy::Fp32Strict)
    }

    pub fn with_precision(ctx: Arc<ComputeContext>, precision: PrecisionPolicy) -> Self {
        Self {
            ctx,
            precision,
            nodes: Vec::with_capacity(64),
        }
    }

    pub const fn precision(&self) -> PrecisionPolicy {
        self.precision
    }

    pub fn ctx(&self) -> &Arc<ComputeContext> {
        &self.ctx
    }

    fn push(&mut self, data: DenseTensor, requires_grad: bool, op: OpRecord) -> TrackedTensor {
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode { requires_grad, op });
        TrackedTensor {
            id,
            data,
            requires_grad,
        }
    }

    /// Registers an input or trainable parameter leaf on the tape.
    pub fn leaf(&mut self, data: DenseTensor, requires_grad: bool) -> TrackedTensor {
        self.push(data, requires_grad, OpRecord::Leaf)
    }

    pub fn add(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = add(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Add { a: a.id, b: b.id }))
    }

    pub fn reshape(&mut self, x: &TrackedTensor, new_dims: &[i64]) -> ComputeResult<TrackedTensor> {
        let orig_dims: Vec<i64> = x
            .data
            .shape()
            .as_slice()
            .iter()
            .map(|d| d.as_concrete().unwrap_or(0))
            .collect();
        let out = x.data.reshape(new_dims)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Reshape {
                x: x.id,
                orig_dims,
            },
        ))
    }

    pub fn transpose_12(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = transpose_12(&self.ctx, &x.data)?;
        Ok(self.push(out, x.requires_grad, OpRecord::Transpose12 { x: x.id }))
    }

    pub fn matmul(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        transpose_b: bool,
    ) -> ComputeResult<TrackedTensor> {
        // Automatic Mixed-Precision (AMP): when `MixedBf16` is active and master weights are F32,
        // cast operands to BF16 -> execute cuBLASLt BF16 Tensor Core GEMM -> cast output to F32!
        let out = if self.precision == PrecisionPolicy::MixedBf16
            && a.data.dtype() == ScalarDType::F32
            && b.data.dtype() == ScalarDType::F32
            && b.data.rank() == 2
        {
            let a_bf = cast_f32_to_bf16(&self.ctx, &a.data)?;
            let b_bf = cast_f32_to_bf16(&self.ctx, &b.data)?;
            let y_bf = matmul_ex(&self.ctx, &a_bf, &b_bf, false, transpose_b)?;
            cast_bf16_to_f32(&self.ctx, &y_bf)?
        } else {
            matmul_ex(&self.ctx, &a.data, &b.data, false, transpose_b)?
        };
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::MatMul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
                transpose_b,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn embedding(
        &mut self,
        table: &TrackedTensor,
        ids: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = embedding(&self.ctx, &table.data, ids)?;
        let vocab = table.data.dims()[0];
        let op = if table.requires_grad {
            OpRecord::Embedding {
                table: table.id,
                ids: ids.clone(),
                vocab,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, table.requires_grad, op))
    }

    pub fn rmsnorm(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, rstd) = rmsnorm(&self.ctx, &x.data, &w.data, eps)?;
        let req = x.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::RmsNorm {
                x: x.id,
                w: w.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn rope(
        &mut self,
        x: &TrackedTensor,
        theta: f32,
        pos_offset: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = rope(&self.ctx, &x.data, theta, pos_offset)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Rope {
                x: x.id,
                theta,
                pos_offset,
            },
        ))
    }

    pub fn softmax(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = softmax(&self.ctx, &x.data)?;
        let op = if x.requires_grad {
            OpRecord::Softmax {
                x: x.id,
                y_val: out.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, op))
    }

    pub fn swiglu(
        &mut self,
        gate: &TrackedTensor,
        up: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = swiglu(&self.ctx, &gate.data, &up.data)?;
        let req = gate.requires_grad || up.requires_grad;
        let op = if req {
            OpRecord::SwiGlu {
                gate: gate.id,
                up: up.id,
                gate_val: gate.data.clone(),
                up_val: up.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sdpa(
        &mut self,
        q: &TrackedTensor,
        k: &TrackedTensor,
        v: &TrackedTensor,
        is_causal: bool,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = sdpa(&self.ctx, &q.data, &k.data, &v.data, is_causal)?;
        let req = q.requires_grad || k.requires_grad || v.requires_grad;
        let op = if req {
            OpRecord::Sdpa {
                q: q.id,
                k: k.id,
                v: v.id,
                q_val: q.data.clone(),
                k_val: k.data.clone(),
                v_val: v.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                is_causal,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Fused Cross-Entropy Loss: records exact `dlogits` on the tape and returns `(loss_f32, loss_node_id)`.
    pub fn cross_entropy_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = cross_entropy_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    fn push_scalar_loss(&mut self, pred: &TrackedTensor, dpred: DenseTensor) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: pred.requires_grad,
            op: OpRecord::CrossEntropy {
                logits: pred.id,
                dlogits: dpred,
            },
        });
        id
    }

    pub fn mse_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = mse_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn l1_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = l1_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn huber_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
        delta: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = huber_loss_fwd_bwd(&self.ctx, &pred.data, target, delta)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn bce_with_logits_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx) = bce_with_logits_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dx)))
    }

    pub fn kl_div_loss(
        &mut self,
        log_probs: &TrackedTensor,
        target_probs: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlq) = kl_div_fwd_bwd(&self.ctx, &log_probs.data, target_probs)?;
        Ok((loss, self.push_scalar_loss(log_probs, dlq)))
    }

    pub fn sub(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = sub(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Sub { a: a.id, b: b.id }))
    }

    pub fn mul(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = mul(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::Mul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn scale(&mut self, x: &TrackedTensor, factor: f32) -> ComputeResult<TrackedTensor> {
        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&x.data), x.data.dtype())?;
        zero_f32(&self.ctx, &mut z)?;
        let mut out = add(&self.ctx, &x.data, &z)?;
        scale_inplace_f32(&self.ctx, &mut out, factor)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Scale { x: x.id, factor },
        ))
    }

    pub fn add_bias(
        &mut self,
        x: &TrackedTensor,
        bias: &TrackedTensor,
        axis: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = add_bias(&self.ctx, &x.data, &bias.data, axis)?;
        let req = x.requires_grad || bias.requires_grad;
        Ok(self.push(
            out,
            req,
            OpRecord::AddBias {
                x: x.id,
                bias: bias.id,
                axis,
            },
        ))
    }

    pub fn activation(
        &mut self,
        x: &TrackedTensor,
        op: ActivationOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = activation(&self.ctx, &x.data, op)?;
        let rec = if x.requires_grad {
            OpRecord::Activation {
                x: x.id,
                x_val: x.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn relu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Relu)
    }
    pub fn gelu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Gelu)
    }
    pub fn silu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Silu)
    }
    pub fn sigmoid(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Sigmoid)
    }
    pub fn tanh(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Tanh)
    }

    pub fn dropout(
        &mut self,
        x: &TrackedTensor,
        p: f32,
        seed: u64,
    ) -> ComputeResult<TrackedTensor> {
        let out = dropout(&self.ctx, &x.data, p, seed)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Dropout { x: x.id, p, seed },
        ))
    }

    pub fn layernorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) = layernorm(&self.ctx, &x.data, &gamma.data, &beta.data, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::LayerNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn groupnorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        num_groups: usize,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) =
            groupnorm(&self.ctx, &x.data, &gamma.data, &beta.data, num_groups, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::GroupNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
                num_groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Pure-functional BatchNorm2d on Tape: returns `(y, new_running_mean, new_running_var)`.
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        running_mean: &DenseTensor,
        running_var: &DenseTensor,
        is_train: bool,
        momentum: f32,
        eps: f32,
    ) -> ComputeResult<(TrackedTensor, DenseTensor, DenseTensor)> {
        let (out, save_mean, save_rstd, nrm, nrv) = batchnorm2d(
            &self.ctx,
            &x.data,
            &gamma.data,
            &beta.data,
            running_mean,
            running_var,
            is_train,
            momentum,
            eps,
        )?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::BatchNorm2d {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                save_mean,
                save_rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(out, req, op), nrm, nrv))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv1d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv1d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn max_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let (out, argmax) = max_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::MaxPool2d {
                x: x.id,
                argmax,
                in_dims,
            },
        ))
    }

    pub fn avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = avg_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AvgPool2d {
                x: x.id,
                kernel,
                stride,
                padding,
                in_dims,
            },
        ))
    }

    pub fn adaptive_avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        out_hw: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = adaptive_avg_pool2d(&self.ctx, &x.data, out_hw)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AdaptiveAvgPool2d { x: x.id, in_dims },
        ))
    }

    pub fn gcn_aggregate(
        &mut self,
        x: &TrackedTensor,
        edge_src: &DenseTensor,
        edge_dst: &DenseTensor,
        edge_weight: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = gcn_aggregate(&self.ctx, &x.data, edge_src, edge_dst, edge_weight)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::GcnAggregate {
                x: x.id,
                edge_src: edge_src.clone(),
                edge_dst: edge_dst.clone(),
                edge_weight: edge_weight.clone(),
            },
        ))
    }

    /// Pure-functional LIF Spiking Neuron step with exact multi-output BPTT surrogate adjoint.
    /// Returns `(spikes, v_next)`.
    pub fn lif_step(
        &mut self,
        x: &TrackedTensor,
        v_prev: &TrackedTensor,
        beta: f32,
        threshold: f32,
        surrogate_alpha: f32,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor)> {
        let (spikes, v_next, v_pre) = lif_step(&self.ctx, &x.data, &v_prev.data, beta, threshold)?;
        let req = x.requires_grad || v_prev.requires_grad;
        let v_next_id = NodeId(self.nodes.len() + 1);
        let spikes_t = self.push(
            spikes,
            req,
            OpRecord::LifSpikes {
                x: x.id,
                v_prev: v_prev.id,
                v_pre,
                v_next_id,
                beta,
                threshold,
                surrogate_alpha,
            },
        );
        let v_next_t = self.push(v_next, req, OpRecord::LifVNext);
        debug_assert_eq!(v_next_t.id, v_next_id);
        Ok((spikes_t, v_next_t))
    }

    /// Pure-functional AELIF (AdEx) Spiking Neuron step with exact coupled 2D `(V, w)` BPTT adjoint.
    /// Returns `(spikes, v_next, w_next)`.
    pub fn aelif_step(
        &mut self,
        current: &TrackedTensor,
        v_prev: &TrackedTensor,
        w_prev: &TrackedTensor,
        params: AelifParams,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
    ) -> ComputeResult<(TrackedTensor, TrackedTensor, TrackedTensor)> {
        let (spikes, v_next, w_next, v_pre) =
            aelif_step(&self.ctx, &current.data, &v_prev.data, &w_prev.data, params)?;
        let req = current.requires_grad || v_prev.requires_grad || w_prev.requires_grad;
        let v_next_id = NodeId(self.nodes.len() + 1);
        let w_next_id = NodeId(self.nodes.len() + 2);
        let spikes_t = self.push(
            spikes,
            req,
            OpRecord::AelifSpikes {
                current: current.id,
                v_prev: v_prev.id,
                w_prev: w_prev.id,
                v_prev_val: v_prev.data.clone(),
                v_pre,
                v_next_id,
                w_next_id,
                params,
                surrogate,
                surrogate_alpha,
            },
        );
        let v_next_t = self.push(v_next, req, OpRecord::AelifStateOut);
        let w_next_t = self.push(w_next, req, OpRecord::AelifStateOut);
        debug_assert_eq!(v_next_t.id, v_next_id);
        debug_assert_eq!(w_next_t.id, w_next_id);
        Ok((spikes_t, v_next_t, w_next_t))
    }

    /// Differentiable 2D FNO Spectral Convolution (`[B, C_in, H, W] -> [B, C_out, H, W]`)
    /// with exact Wirtinger backward into `(x, weight_re, weight_im)`.
    pub fn spectral_conv2d(
        &mut self,
        x: &TrackedTensor,
        weight_re: &TrackedTensor,
        weight_im: &TrackedTensor,
        modes_h: usize,
        modes_w: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = spectral_conv2d_fwd(
            &self.ctx,
            &x.data,
            &weight_re.data,
            &weight_im.data,
            modes_h,
            modes_w,
        )?;
        let req = x.requires_grad || weight_re.requires_grad || weight_im.requires_grad;
        let op = if req {
            OpRecord::SpectralConv2d {
                x: x.id,
                w_re: weight_re.id,
                w_im: weight_im.id,
                x_val: x.data.clone(),
                w_re_val: weight_re.data.clone(),
                w_im_val: weight_im.data.clone(),
                modes_h,
                modes_w,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Differentiable Warp-RNNT 2D log-semiring loss returning `(loss_f32, loss_node_id)`
    /// compatible with [`Tape::backward_from_loss`].
    pub fn rnnt_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &[i32],
        logit_lens: &[i32],
        target_lens: &[i32],
        blank_id: i32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) =
            rnnt_loss_fwd_bwd(&self.ctx, &logits.data, targets, logit_lens, target_lens, blank_id)?;
        let loss_t = DenseTensor::from_f32_slice(&self.ctx, &[1], &[loss])?;
        let node = self.push(
            loss_t,
            logits.requires_grad,
            OpRecord::CrossEntropy {
                logits: logits.id,
                dlogits,
            },
        );
        Ok((loss, node.id))
    }

    /// Differentiable Instant-NGP Multi-Resolution HashGrid trilinear encoding with scatter-add backward into `table`.
    pub fn hash_grid_encode(
        &mut self,
        coords: &DenseTensor,
        table: &TrackedTensor,
        cfg: HashGridConfig,
    ) -> ComputeResult<TrackedTensor> {
        let out = hash_grid_encode_fwd(&self.ctx, coords, &table.data, cfg)?;
        let op = if table.requires_grad {
            OpRecord::HashGridEncode {
                table: table.id,
                coords_val: coords.clone(),
                cfg,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, table.requires_grad, op))
    }

    /// Differentiable 3D Gaussian Splatting rasterizer returning `(rgb [H,W,3], transmittance [H,W])`
    /// with analytical backward into `(means2d, conics, colors, opacities)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_splat_rasterize(
        &mut self,
        means2d: &TrackedTensor,
        conics: &TrackedTensor,
        colors: &TrackedTensor,
        opacities: &TrackedTensor,
        bg_rgb: [f32; 3],
        height: usize,
        width: usize,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (img, trans) = gaussian_splat_rasterize_fwd(
            &self.ctx,
            &means2d.data,
            &conics.data,
            &colors.data,
            &opacities.data,
            bg_rgb,
            height,
            width,
        )?;
        let req = means2d.requires_grad
            || conics.requires_grad
            || colors.requires_grad
            || opacities.requires_grad;
        let op = if req {
            OpRecord::GaussianSplatRasterize {
                means2d: means2d.id,
                conics: conics.id,
                colors: colors.id,
                opacities: opacities.id,
                means2d_val: means2d.data.clone(),
                conics_val: conics.data.clone(),
                colors_val: colors.data.clone(),
                opacities_val: opacities.data.clone(),
                bg_rgb,
                height,
                width,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(img, req, op), trans))
    }

    /// Differentiable NeRF volumetric emission-absorption quadrature returning
    /// `(rgb_tracked [N_rays, 3], depth [N_rays], acc_opacity [N_rays])`.
    #[allow(clippy::too_many_arguments)]
    pub fn nerf_volume_render(
        &mut self,
        sigmas: &TrackedTensor,
        rgbs: &TrackedTensor,
        deltas: &[f32],
        z_vals: &[f32],
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> ComputeResult<(TrackedTensor, DenseTensor, DenseTensor)> {
        let sig_h = sigmas.data.to_vec::<f32>(&self.ctx)?;
        let rgb_h = rgbs.data.to_vec::<f32>(&self.ctx)?;
        let (rgb_out, depth_out, acc_out, _) =
            nerf_volume_render_fwd(&sig_h, &rgb_h, deltas, z_vals, n_rays, n_samples, bg_rgb);
        let rgb_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64, 3], &rgb_out)?;
        let depth_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64], &depth_out)?;
        let acc_t = DenseTensor::from_f32_slice(&self.ctx, &[n_rays as i64], &acc_out)?;
        let req = sigmas.requires_grad || rgbs.requires_grad;
        let op = if req {
            OpRecord::NerfVolumeRender {
                sigmas: sigmas.id,
                rgbs: rgbs.id,
                sigmas_val: sigmas.data.clone(),
                rgbs_val: rgbs.data.clone(),
                deltas: deltas.to_vec(),
                n_rays,
                n_samples,
                bg_rgb,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(rgb_t, req, op), depth_t, acc_t))
    }

    pub fn conv3d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 3],
        padding: [usize; 3],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv3d(&self.ctx, &x.data, &w.data, bias.map(|b| &b.data), stride, padding)?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv3d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn conv_transpose2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = conv_transpose2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::ConvTranspose2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deform_conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        offset: &TrackedTensor,
        mask: &TrackedTensor,
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = deform_conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            &offset.data,
            &mask.data,
            stride,
            padding,
        )?;
        let req = x.requires_grad || w.requires_grad || offset.requires_grad || mask.requires_grad;
        let op = if req {
            OpRecord::DeformConv2d {
                x: x.id,
                w: w.id,
                offset: offset.id,
                mask: mask.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                offset_val: offset.data.clone(),
                mask_val: mask.data.clone(),
                stride,
                padding,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn spectral_conv1d(
        &mut self,
        x: &TrackedTensor,
        w_real: &TrackedTensor,
        w_imag: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = spectral_conv1d(&self.ctx, &x.data, &w_real.data, &w_imag.data)?;
        let req = x.requires_grad || w_real.requires_grad || w_imag.requires_grad;
        let op = if req {
            OpRecord::SpectralConv1d {
                x: x.id,
                w_real: w_real.id,
                w_imag: w_imag.id,
                x_val: x.data.clone(),
                wr_val: w_real.data.clone(),
                wi_val: w_imag.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ssm_scan(
        &mut self,
        x: &TrackedTensor,
        a: &TrackedTensor,
        b_in: &TrackedTensor,
        c_out: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let (out, h_states) = ssm_scan(&self.ctx, &x.data, &a.data, &b_in.data, &c_out.data)?;
        let req = x.requires_grad || a.requires_grad || b_in.requires_grad || c_out.requires_grad;
        let op = if req {
            OpRecord::SsmScan {
                x: x.id,
                a: a.id,
                b_in: b_in.id,
                c_out: c_out.id,
                x_val: x.data.clone(),
                a_val: a.data.clone(),
                b_val: b_in.data.clone(),
                c_val: c_out.data.clone(),
                h_states,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn ctc_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &[Vec<u32>],
        blank: u32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = ctc_loss_fwd_bwd(&self.ctx, &logits.data, targets, blank)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    pub fn triplet_margin_loss(
        &mut self,
        anchor: &TrackedTensor,
        positive: &TrackedTensor,
        negative: &TrackedTensor,
        margin: f32,
        eps: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, da, dp, dn) = triplet_margin_loss_fwd_bwd(
            &self.ctx,
            &anchor.data,
            &positive.data,
            &negative.data,
            margin,
            eps,
        )?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: anchor.requires_grad || positive.requires_grad || negative.requires_grad,
            op: OpRecord::TripletLoss {
                a: anchor.id,
                p: positive.id,
                n: negative.id,
                da,
                dp,
                dn,
            },
        });
        Ok((loss, id))
    }

    pub fn e3_cg_tp(
        &mut self,
        x: &TrackedTensor,
        y_sh: &TrackedTensor,
        w: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = e3_cg_tp(&self.ctx, &x.data, &y_sh.data, &w.data)?;
        let req = x.requires_grad || y_sh.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::E3CgTp {
                x: x.id,
                y_sh: y_sh.id,
                w: w.id,
                x_val: x.data.clone(),
                y_sh_val: y_sh.data.clone(),
                w_val: w.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sparse_conv3d(
        &mut self,
        feats: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        rulebook: &VoxelRulebook,
    ) -> ComputeResult<TrackedTensor> {
        let out = sparse_conv3d_rulebook(
            &self.ctx,
            &feats.data,
            &w.data,
            bias.map(|b| &b.data),
            rulebook,
        )?;
        let req = feats.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::SparseConv3d {
                feats: feats.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                feats_val: feats.data.clone(),
                w_val: w.data.clone(),
                rulebook: rulebook.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    // ---- Priority 1: Universal PyTorch Tensor Core (Broadcast, Math, Reductions, Views & Indexing) ----

    pub fn binary_broadcast(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        op: BinaryBroadcastOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = binary_broadcast(&self.ctx, &a.data, &b.data, op)?;
        let req = a.requires_grad || b.requires_grad;
        let rec = if req {
            OpRecord::BinaryBroadcast {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn div(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.binary_broadcast(a, b, BinaryBroadcastOp::Div)
    }

    pub fn unary_math(
        &mut self,
        x: &TrackedTensor,
        op: UnaryMathOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = unary_math(&self.ctx, &x.data, op)?;
        let rec = if x.requires_grad {
            OpRecord::UnaryMath {
                x: x.id,
                x_val: x.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn exp(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Exp) }
    pub fn log(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Log) }
    pub fn sqrt(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Sqrt) }
    pub fn rsqrt(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Rsqrt) }
    pub fn abs(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Abs) }
    pub fn neg(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Neg) }
    pub fn sin(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Sin) }
    pub fn cos(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Cos) }
    pub fn pow_scalar(&mut self, x: &TrackedTensor, p: f32) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::PowScalar(p)) }
    pub fn clamp(&mut self, x: &TrackedTensor, lo: f32, hi: f32) -> ComputeResult<TrackedTensor> { self.unary_math(x, UnaryMathOp::Clamp(lo, hi)) }

    pub fn where_select(
        &mut self,
        mask: &DenseTensor,
        x: &TrackedTensor,
        y: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = where_select(&self.ctx, mask, &x.data, &y.data)?;
        let req = x.requires_grad || y.requires_grad;
        let rec = if req {
            OpRecord::WhereSelect {
                x: x.id,
                y: y.id,
                mask: mask.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn masked_fill(
        &mut self,
        x: &TrackedTensor,
        mask: &DenseTensor,
        value: f32,
    ) -> ComputeResult<TrackedTensor> {
        let out = masked_fill(&self.ctx, &x.data, mask, value)?;
        let rec = if x.requires_grad {
            OpRecord::MaskedFill {
                x: x.id,
                mask: mask.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn tril(&mut self, x: &TrackedTensor, diagonal: i32) -> ComputeResult<TrackedTensor> {
        let out = tril_triu(&self.ctx, &x.data, diagonal, false)?;
        let rec = if x.requires_grad {
            OpRecord::TrilTriu { x: x.id, diagonal, upper: false }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn triu(&mut self, x: &TrackedTensor, diagonal: i32) -> ComputeResult<TrackedTensor> {
        let out = tril_triu(&self.ctx, &x.data, diagonal, true)?;
        let rec = if x.requires_grad {
            OpRecord::TrilTriu { x: x.id, diagonal, upper: true }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn sum_dim(&mut self, x: &TrackedTensor, dim: usize, keepdim: bool) -> ComputeResult<TrackedTensor> {
        let out = sum_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::SumMeanDim { x: x.id, in_dims: tensor_dims_i64(&x.data), dim, is_mean: false }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn mean_dim(&mut self, x: &TrackedTensor, dim: usize, keepdim: bool) -> ComputeResult<TrackedTensor> {
        let out = mean_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::SumMeanDim { x: x.id, in_dims: tensor_dims_i64(&x.data), dim, is_mean: true }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn max_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = max_min_dim(&self.ctx, &x.data, dim, true, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::MaxMinDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn min_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = max_min_dim(&self.ctx, &x.data, dim, false, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::MaxMinDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn var_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        unbiased: bool,
        keepdim: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = var_dim(&self.ctx, &x.data, dim, unbiased, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::VarDim { x: x.id, x_val: x.data.clone(), dim, unbiased }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn logsumexp_dim(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        keepdim: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = logsumexp_dim(&self.ctx, &x.data, dim, keepdim)?;
        let rec = if x.requires_grad {
            OpRecord::LogSumExpDim {
                x: x.id,
                x_val: x.data.clone(),
                lse_val: out.clone(),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn cumsum_dim(&mut self, x: &TrackedTensor, dim: usize) -> ComputeResult<TrackedTensor> {
        let out = cumsum_dim(&self.ctx, &x.data, dim, false)?;
        let rec = if x.requires_grad {
            OpRecord::CumSumDim { x: x.id, dim }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn topk_dim(
        &mut self,
        x: &TrackedTensor,
        k: usize,
        dim: usize,
        largest: bool,
    ) -> ComputeResult<(TrackedTensor, DenseTensor)> {
        let (vals, indices) = topk_dim(&self.ctx, &x.data, k, dim, largest)?;
        let rec = if x.requires_grad {
            OpRecord::TopKDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(vals, x.requires_grad, rec), indices))
    }

    pub fn permute(&mut self, x: &TrackedTensor, perm: &[usize]) -> ComputeResult<TrackedTensor> {
        let out = permute_nd(&self.ctx, &x.data, perm)?;
        let mut inv = vec![0usize; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let rec = if x.requires_grad {
            OpRecord::PermuteNd { x: x.id, inv_perm: inv }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn cat(&mut self, tensors: &[&TrackedTensor], dim: usize) -> ComputeResult<TrackedTensor> {
        let raw: Vec<&DenseTensor> = tensors.iter().map(|t| &t.data).collect();
        let out = cat_dim(&self.ctx, &raw, dim)?;
        let req = tensors.iter().any(|t| t.requires_grad);
        let rec = if req {
            OpRecord::CatDim {
                inputs: tensors.iter().map(|t| (t.id, t.data.dims()[dim])).collect(),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn stack(&mut self, tensors: &[&TrackedTensor], dim: usize) -> ComputeResult<TrackedTensor> {
        let raw: Vec<&DenseTensor> = tensors.iter().map(|t| &t.data).collect();
        let out = stack_dim(&self.ctx, &raw, dim)?;
        let req = tensors.iter().any(|t| t.requires_grad);
        let rec = if req {
            OpRecord::StackDim {
                inputs: tensors.iter().map(|t| t.id).collect(),
                orig_dims: tensor_dims_i64(&tensors[0].data),
                dim,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn slice(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        start: usize,
        end: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = slice_dim(&self.ctx, &x.data, dim, start, end)?;
        let rec = if x.requires_grad {
            OpRecord::SliceDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                start,
                end,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn gather(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        indices: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = gather_dim(&self.ctx, &x.data, dim, indices)?;
        let rec = if x.requires_grad {
            OpRecord::GatherDim {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn scatter_add(
        &mut self,
        out_dims: &[i64],
        dim: usize,
        indices: &DenseTensor,
        src: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = scatter_add_dim(&self.ctx, out_dims, dim, indices, &src.data)?;
        let rec = if src.requires_grad {
            OpRecord::ScatterAddDim {
                src: src.id,
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, src.requires_grad, rec))
    }

    pub fn index_select(
        &mut self,
        x: &TrackedTensor,
        dim: usize,
        indices: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = index_select(&self.ctx, &x.data, dim, indices)?;
        let rec = if x.requires_grad {
            OpRecord::IndexSelect {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                dim,
                indices: indices.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    // ---- Priority 2: PReLU, LogSoftmax, GeGLU & Enhanced Losses ----

    pub fn prelu(&mut self, x: &TrackedTensor, w: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = prelu(&self.ctx, &x.data, &w.data)?;
        let req = x.requires_grad || w.requires_grad;
        let rec = if req {
            OpRecord::PReLU {
                x: x.id,
                w: w.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn log_softmax(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = log_softmax(&self.ctx, &x.data)?;
        let rec = if x.requires_grad {
            OpRecord::LogSoftmax {
                x: x.id,
                y_val: out.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn geglu(
        &mut self,
        gate: &TrackedTensor,
        up: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = geglu(&self.ctx, &gate.data, &up.data)?;
        let req = gate.requires_grad || up.requires_grad;
        let rec = if req {
            OpRecord::GeGlu {
                gate: gate.id,
                up: up.id,
                gate_val: gate.data.clone(),
                up_val: up.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    pub fn nll_loss(
        &mut self,
        log_probs: &TrackedTensor,
        targets: &DenseTensor,
        ignore_index: Option<u32>,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogp) = nll_loss_fwd_bwd(&self.ctx, &log_probs.data, targets, ignore_index, reduction)?;
        Ok((loss, self.push_scalar_loss(log_probs, dlogp)))
    }

    pub fn cross_entropy_loss_ex(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
        ignore_index: Option<u32>,
        label_smoothing: f32,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = cross_entropy_ex_fwd_bwd(
            &self.ctx,
            &logits.data,
            targets,
            ignore_index,
            label_smoothing,
            reduction,
        )?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    pub fn smooth_l1_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
        beta: f32,
        reduction: LossReduction,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dpred) = smooth_l1_loss_fwd_bwd(&self.ctx, &pred.data, target, beta, reduction)?;
        Ok((loss, self.push_scalar_loss(pred, dpred)))
    }

    pub fn cosine_embedding_loss(
        &mut self,
        x1: &TrackedTensor,
        x2: &TrackedTensor,
        y_sign: &DenseTensor,
        margin: f32,
        eps: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx1, dx2) =
            cosine_embedding_loss_fwd_bwd(&self.ctx, &x1.data, &x2.data, y_sign, margin, eps)?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: x1.requires_grad || x2.requires_grad,
            op: OpRecord::PairLoss { x1: x1.id, x2: x2.id, dx1, dx2 },
        });
        Ok((loss, id))
    }

    pub fn margin_ranking_loss(
        &mut self,
        x1: &TrackedTensor,
        x2: &TrackedTensor,
        y_sign: &DenseTensor,
        margin: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx1, dx2) =
            margin_ranking_loss_fwd_bwd(&self.ctx, &x1.data, &x2.data, y_sign, margin)?;
        let id = NodeId(self.nodes.len());
        self.nodes.push(TapeNode {
            requires_grad: x1.requires_grad || x2.requires_grad,
            op: OpRecord::PairLoss { x1: x1.id, x2: x2.id, dx1, dx2 },
        });
        Ok((loss, id))
    }

    pub fn interpolate_2d(
        &mut self,
        x: &TrackedTensor,
        out_hw: [usize; 2],
        mode: InterpolateMode,
        align_corners: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = interpolate_2d(&self.ctx, &x.data, out_hw, mode, align_corners)?;
        let rec = if x.requires_grad {
            OpRecord::Interpolate2d {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                mode,
                align_corners,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn pad_2d(
        &mut self,
        x: &TrackedTensor,
        pad: [usize; 4],
        mode: PadMode,
    ) -> ComputeResult<TrackedTensor> {
        let out = pad_2d(&self.ctx, &x.data, pad, mode)?;
        let rec = if x.requires_grad {
            OpRecord::Pad2d {
                x: x.id,
                in_dims: tensor_dims_i64(&x.data),
                pad,
                mode,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn grouped_dropout(
        &mut self,
        x: &TrackedTensor,
        group_size: usize,
        p: f32,
        seed: u64,
    ) -> ComputeResult<TrackedTensor> {
        let out = grouped_dropout(&self.ctx, &x.data, group_size, p, seed)?;
        let rec = if x.requires_grad {
            OpRecord::GroupedDropout { x: x.id, group_size, p, seed }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    /// Differentiable MSA2 Shared-KV Rotary-Free-Value Sparse Attention (`OpCode 0x0207`),
    /// backed by device-resident GPU `msa2_shared_kv_sparse_attn_fwd` and `msa2_shared_kv_sparse_attn_bwd`
    /// (`dQ` + merged on-chip `dKVAccm`).
    pub fn msa2_sparse_attn(
        &mut self,
        q: &TrackedTensor,
        kv_shared: &TrackedTensor,
        topk_blocks: &DenseTensor,
        d_r: usize,
        block_tokens: usize,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = msa2_shared_kv_sparse_attn_fwd(
            &self.ctx,
            &q.data,
            &kv_shared.data,
            topk_blocks,
            d_r,
            block_tokens,
        )?;
        let req = q.requires_grad || kv_shared.requires_grad;
        let rec = if req {
            OpRecord::Msa2SparseAttn {
                q: q.id,
                kv_shared: kv_shared.id,
                q_val: q.data.clone(),
                kv_val: kv_shared.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                topk_blocks: topk_blocks.clone(),
                d_r,
                block_tokens,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, rec))
    }

    /// NumericFirewall: validates that a host-accessible FP32 tensor contains no NaN/Inf.
    #[inline]
    fn validate_host_f32_finite(t: &DenseTensor, msg: &'static str) -> ComputeResult<()> {
        if let Ok(slice) = t.as_host_f32() {
            synop_dtype::validate_slice_f32(slice)
                .map_err(|_| ComputeError::InvalidArgument(msg))?;
        }
        Ok(())
    }

    /// Runs reverse-mode automatic differentiation starting from any scalar loss node
    /// (`CrossEntropy`, `MSE`, `L1`, `Huber`, `BCEWithLogits`, `KLDiv`, `CTC`, `TripletMargin`).
    ///
    /// NumericFirewall: rejects non-finite initial loss gradients (NaN/Inf) before sweeping the tape.
    pub fn backward_from_loss(&self, loss_id: NodeId) -> ComputeResult<GradStore> {
        if loss_id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::backward_from_loss: loss_id out of bounds",
            ));
        }
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        match &self.nodes[loss_id.0].op {
            OpRecord::CrossEntropy { logits, dlogits } => {
                Self::validate_host_f32_finite(
                    dlogits,
                    "Tape::backward_from_loss: non-finite loss gradient (NaN/Inf)",
                )?;
                if self.nodes[logits.0].requires_grad {
                    store.accumulate(&self.ctx, *logits, dlogits.clone())?;
                }
            }
            OpRecord::TripletLoss { a, p, n, da, dp, dn } => {
                Self::validate_host_f32_finite(
                    da,
                    "Tape::backward_from_loss: non-finite triplet anchor gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dp,
                    "Tape::backward_from_loss: non-finite triplet positive gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dn,
                    "Tape::backward_from_loss: non-finite triplet negative gradient (NaN/Inf)",
                )?;
                if self.nodes[a.0].requires_grad {
                    store.accumulate(&self.ctx, *a, da.clone())?;
                }
                if self.nodes[p.0].requires_grad {
                    store.accumulate(&self.ctx, *p, dp.clone())?;
                }
                if self.nodes[n.0].requires_grad {
                    store.accumulate(&self.ctx, *n, dn.clone())?;
                }
            }
            OpRecord::PairLoss { x1, x2, dx1, dx2 } => {
                Self::validate_host_f32_finite(
                    dx1,
                    "Tape::backward_from_loss: non-finite pair loss x1 gradient (NaN/Inf)",
                )?;
                Self::validate_host_f32_finite(
                    dx2,
                    "Tape::backward_from_loss: non-finite pair loss x2 gradient (NaN/Inf)",
                )?;
                if self.nodes[x1.0].requires_grad {
                    store.accumulate(&self.ctx, *x1, dx1.clone())?;
                }
                if self.nodes[x2.0].requires_grad {
                    store.accumulate(&self.ctx, *x2, dx2.clone())?;
                }
            }
            _ => {}
        }
        self.sweep_reverse(loss_id.0.saturating_sub(1), &mut store)?;
        Ok(store)
    }

    /// Runs reverse-mode automatic differentiation from any tensor node with an explicit upstream `grad_out`.
    ///
    /// NumericFirewall: rejects non-finite root loss/output tensor or `grad_out` (NaN/Inf)
    /// before propagating gradients through the backward graph.
    pub fn backward(&self, root: &TrackedTensor, grad_out: DenseTensor) -> ComputeResult<GradStore> {
        if root.id.0 >= self.nodes.len() {
            return Err(ComputeError::InvalidArgument(
                "Tape::backward: root node out of bounds",
            ));
        }
        Self::validate_host_f32_finite(
            &root.data,
            "Tape::backward: non-finite root tensor/loss (NaN/Inf)",
        )?;
        Self::validate_host_f32_finite(
            &grad_out,
            "Tape::backward: non-finite root grad_out (NaN/Inf)",
        )?;
        let mut store = GradStore {
            grads: vec![None; self.nodes.len()],
        };
        store.grads[root.id.0] = Some(grad_out);
        self.sweep_reverse(root.id.0, &mut store)?;
        Ok(store)
    }

    fn sweep_reverse(&self, start_idx: usize, store: &mut GradStore) -> ComputeResult<()> {
        for idx in (0..=start_idx).rev() {
            // Special handling for multi-output LIF step (which may receive gradients from
            // `spikes`, `v_next`, or BOTH!).
            if let OpRecord::LifSpikes {
                x,
                v_prev,
                v_pre,
                v_next_id,
                beta,
                threshold,
                surrogate_alpha,
            } = &self.nodes[idx].op
            {
                let ds_opt = store.grads[idx].clone();
                let dvn_opt = store.grads[v_next_id.0].clone();
                if ds_opt.is_none() && dvn_opt.is_none() {
                    continue;
                }
                let dims = tensor_dims_i64(v_pre);
                let ds = match ds_opt {
                    Some(t) => t,
                    None => {
                        let mut z = DenseTensor::allocate(&self.ctx, &dims, v_pre.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        z
                    }
                };
                let dvn = match dvn_opt {
                    Some(t) => t,
                    None => {
                        let mut z = DenseTensor::allocate(&self.ctx, &dims, v_pre.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        z
                    }
                };
                let (dx, dvp) = lif_step_bwd(
                    &self.ctx,
                    &ds,
                    &dvn,
                    v_pre,
                    *beta,
                    *threshold,
                    *surrogate_alpha,
                )?;
                if self.nodes[x.0].requires_grad {
                    store.accumulate(&self.ctx, *x, dx)?;
                }
                if self.nodes[v_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *v_prev, dvp)?;
                }
                continue;
            }

            // Special handling for multi-output AELIF (AdEx) step (gradients from spikes, v_next, w_next).
            if let OpRecord::AelifSpikes {
                current,
                v_prev,
                w_prev,
                v_prev_val,
                v_pre,
                v_next_id,
                w_next_id,
                params,
                surrogate,
                surrogate_alpha,
            } = &self.nodes[idx].op
            {
                let ds_opt = store.grads[idx].clone();
                let dvn_opt = store.grads[v_next_id.0].clone();
                let dwn_opt = store.grads[w_next_id.0].clone();
                if ds_opt.is_none() && dvn_opt.is_none() && dwn_opt.is_none() {
                    continue;
                }
                let dims = tensor_dims_i64(v_pre);
                let ds = match ds_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let dvn = match dvn_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let dwn = match dwn_opt {
                    Some(t) => t,
                    None => DenseTensor::zeros_f32(&self.ctx, &dims)?,
                };
                let (dcurr, dvp, dwp) = aelif_step_bwd(
                    &self.ctx,
                    &ds,
                    &dvn,
                    &dwn,
                    v_prev_val,
                    v_pre,
                    *params,
                    *surrogate,
                    *surrogate_alpha,
                )?;
                if self.nodes[current.0].requires_grad {
                    store.accumulate(&self.ctx, *current, dcurr)?;
                }
                if self.nodes[v_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *v_prev, dvp)?;
                }
                if self.nodes[w_prev.0].requires_grad {
                    store.accumulate(&self.ctx, *w_prev, dwp)?;
                }
                continue;
            }

            let Some(dy) = store.grads[idx].clone() else {
                continue;
            };
            match &self.nodes[idx].op {
                OpRecord::Leaf
                | OpRecord::CrossEntropy { .. }
                | OpRecord::TripletLoss { .. }
                | OpRecord::PairLoss { .. }
                | OpRecord::LifVNext
                | OpRecord::LifSpikes { .. }
                | OpRecord::AelifStateOut
                | OpRecord::AelifSpikes { .. } => {}
                OpRecord::Add { a, b } => {
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, dy.clone())?;
                    }
                    if self.nodes[b.0].requires_grad {
                        store.accumulate(&self.ctx, *b, dy)?;
                    }
                }
                OpRecord::Reshape { x, orig_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = dy.reshape(orig_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Transpose12 { x } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = transpose_12(&self.ctx, &dy)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::MatMul {
                    a,
                    b,
                    a_val,
                    b_val,
                    transpose_b,
                } => {
                    // Forward:
                    // - transpose_b == true:  Y = A @ B^T  => dA = dY @ B,      dB = dY^T @ A
                    // - transpose_b == false: Y = A @ B    => dA = dY @ B^T,    dB = A^T @ dY
                    if self.nodes[a.0].requires_grad {
                        let da = if self.precision == PrecisionPolicy::MixedBf16
                            && dy.dtype() == ScalarDType::F32
                            && b_val.dtype() == ScalarDType::F32
                            && b_val.rank() == 2
                        {
                            let dy_bf = cast_f32_to_bf16(&self.ctx, &dy)?;
                            let b_bf = cast_f32_to_bf16(&self.ctx, b_val)?;
                            let da_bf = matmul_ex(&self.ctx, &dy_bf, &b_bf, false, !*transpose_b)?;
                            cast_bf16_to_f32(&self.ctx, &da_bf)?
                        } else {
                            matmul_ex(&self.ctx, &dy, b_val, false, !*transpose_b)?
                        };
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = if *transpose_b {
                            matmul_ex(&self.ctx, &dy, a_val, true, false)?
                        } else {
                            matmul_ex(&self.ctx, a_val, &dy, true, false)?
                        };
                        store.accumulate(&self.ctx, *b, db)?;
                    }
                }
                OpRecord::RmsNorm {
                    x,
                    w,
                    x_val,
                    w_val,
                    rstd,
                } => {
                    let (dx, dw) = rmsnorm_bwd(&self.ctx, &dy, x_val, w_val, rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                }
                OpRecord::Rope {
                    x,
                    theta,
                    pos_offset,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = rope_bwd(&self.ctx, &dy, *theta, *pos_offset)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Softmax { x, y_val } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = softmax_bwd(&self.ctx, &dy, y_val)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::SwiGlu {
                    gate,
                    up,
                    gate_val,
                    up_val,
                } => {
                    let (dg, du) = swiglu_bwd(&self.ctx, &dy, gate_val, up_val)?;
                    if self.nodes[gate.0].requires_grad {
                        store.accumulate(&self.ctx, *gate, dg)?;
                    }
                    if self.nodes[up.0].requires_grad {
                        store.accumulate(&self.ctx, *up, du)?;
                    }
                }
                OpRecord::Sdpa {
                    q,
                    k,
                    v,
                    q_val,
                    k_val,
                    v_val,
                    o_val,
                    lse_val,
                    is_causal,
                } => {
                    let (dq, dk, dv) = sdpa_bwd(
                        &self.ctx,
                        &dy,
                        q_val,
                        k_val,
                        v_val,
                        o_val,
                        lse_val,
                        *is_causal,
                    )?;
                    if self.nodes[q.0].requires_grad {
                        store.accumulate(&self.ctx, *q, dq)?;
                    }
                    if self.nodes[k.0].requires_grad {
                        store.accumulate(&self.ctx, *k, dk)?;
                    }
                    if self.nodes[v.0].requires_grad {
                        store.accumulate(&self.ctx, *v, dv)?;
                    }
                }
                OpRecord::Embedding { table, ids, vocab } => {
                    if self.nodes[table.0].requires_grad {
                        let dt = embedding_bwd(&self.ctx, &dy, ids, *vocab)?;
                        store.accumulate(&self.ctx, *table, dt)?;
                    }
                }
                OpRecord::Sub { a, b } => {
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, dy.clone())?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&dy), dy.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        let neg_dy = sub(&self.ctx, &z, &dy)?;
                        store.accumulate(&self.ctx, *b, neg_dy)?;
                    }
                }
                OpRecord::Mul { a, b, a_val, b_val } => {
                    if self.nodes[a.0].requires_grad {
                        let da = mul(&self.ctx, &dy, b_val)?;
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b.0].requires_grad {
                        let db = mul(&self.ctx, &dy, a_val)?;
                        store.accumulate(&self.ctx, *b, db)?;
                    }
                }
                OpRecord::Scale { x, factor } => {
                    if self.nodes[x.0].requires_grad {
                        let mut z = DenseTensor::allocate(&self.ctx, &tensor_dims_i64(&dy), dy.dtype())?;
                        zero_f32(&self.ctx, &mut z)?;
                        let mut dx = add(&self.ctx, &dy, &z)?;
                        scale_inplace_f32(&self.ctx, &mut dx, *factor)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AddBias { x, bias, axis } => {
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dy.clone())?;
                    }
                    if self.nodes[bias.0].requires_grad {
                        let db = bias_bwd(&self.ctx, &dy, *axis)?;
                        store.accumulate(&self.ctx, *bias, db)?;
                    }
                }
                OpRecord::Activation { x, x_val, op } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = activation_bwd(&self.ctx, &dy, x_val, *op)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Dropout { x, p, seed } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = dropout(&self.ctx, &dy, *p, *seed)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::LayerNorm {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    mean,
                    rstd,
                } => {
                    let (dx, dg, db) =
                        layernorm_bwd(&self.ctx, &dy, x_val, gamma_val, mean, rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::GroupNorm {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    mean,
                    rstd,
                    num_groups,
                } => {
                    let (dx, dg, db) = groupnorm_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        gamma_val,
                        mean,
                        rstd,
                        *num_groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::BatchNorm2d {
                    x,
                    gamma,
                    beta,
                    x_val,
                    gamma_val,
                    save_mean,
                    save_rstd,
                } => {
                    let (dx, dg, db) =
                        batchnorm2d_bwd(&self.ctx, &dy, x_val, gamma_val, save_mean, save_rstd)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[gamma.0].requires_grad {
                        store.accumulate(&self.ctx, *gamma, dg)?;
                    }
                    if self.nodes[beta.0].requires_grad {
                        store.accumulate(&self.ctx, *beta, db)?;
                    }
                }
                OpRecord::Conv2d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                    dilation,
                    groups,
                } => {
                    let (dx, dw, db) = conv2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
                        *dilation,
                        *groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::Conv1d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                    dilation,
                    groups,
                } => {
                    let (dx, dw, db) = conv1d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
                        *dilation,
                        *groups,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::MaxPool2d { x, argmax, in_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = max_pool2d_bwd(&self.ctx, &dy, argmax, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AvgPool2d {
                    x,
                    kernel,
                    stride,
                    padding,
                    in_dims,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx =
                            avg_pool2d_bwd(&self.ctx, &dy, *kernel, *stride, *padding, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::AdaptiveAvgPool2d { x, in_dims } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = adaptive_avg_pool2d_bwd(&self.ctx, &dy, in_dims)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::GcnAggregate {
                    x,
                    edge_src,
                    edge_dst,
                    edge_weight,
                } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = gcn_aggregate_bwd(&self.ctx, &dy, edge_src, edge_dst, edge_weight)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Conv3d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, db) =
                        conv3d_bwd(&self.ctx, &dy, x_val, w_val, bias.is_some(), *stride, *padding)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::ConvTranspose2d {
                    x,
                    w,
                    bias,
                    x_val,
                    w_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, db) = conv_transpose2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        bias.is_some(),
                        *stride,
                        *padding,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::DeformConv2d {
                    x,
                    w,
                    offset,
                    mask,
                    x_val,
                    w_val,
                    offset_val,
                    mask_val,
                    stride,
                    padding,
                } => {
                    let (dx, dw, doff, dm) = deform_conv2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_val,
                        offset_val,
                        mask_val,
                        *stride,
                        *padding,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if self.nodes[offset.0].requires_grad {
                        store.accumulate(&self.ctx, *offset, doff)?;
                    }
                    if self.nodes[mask.0].requires_grad {
                        store.accumulate(&self.ctx, *mask, dm)?;
                    }
                }
                OpRecord::SpectralConv1d {
                    x,
                    w_real,
                    w_imag,
                    x_val,
                    wr_val,
                    wi_val,
                } => {
                    let (dx, dwr, dwi) =
                        spectral_conv1d_bwd(&self.ctx, &dy, x_val, wr_val, wi_val)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w_real.0].requires_grad {
                        store.accumulate(&self.ctx, *w_real, dwr)?;
                    }
                    if self.nodes[w_imag.0].requires_grad {
                        store.accumulate(&self.ctx, *w_imag, dwi)?;
                    }
                }
                OpRecord::SsmScan {
                    x,
                    a,
                    b_in,
                    c_out,
                    x_val,
                    a_val,
                    b_val,
                    c_val,
                    h_states,
                } => {
                    let (dx, da, db, dc) =
                        ssm_scan_bwd(&self.ctx, &dy, x_val, a_val, b_val, c_val, h_states)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b_in.0].requires_grad {
                        store.accumulate(&self.ctx, *b_in, db)?;
                    }
                    if self.nodes[c_out.0].requires_grad {
                        store.accumulate(&self.ctx, *c_out, dc)?;
                    }
                }
                OpRecord::E3CgTp {
                    x,
                    y_sh,
                    w,
                    x_val,
                    y_sh_val,
                    w_val,
                } => {
                    let (dx, dysh, dw) = e3_cg_tp_bwd(&self.ctx, &dy, x_val, y_sh_val, w_val)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[y_sh.0].requires_grad {
                        store.accumulate(&self.ctx, *y_sh, dysh)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                }
                OpRecord::SparseConv3d {
                    feats,
                    w,
                    bias,
                    feats_val,
                    w_val,
                    rulebook,
                } => {
                    let (df, dw, db) = sparse_conv3d_rulebook_bwd(
                        &self.ctx,
                        &dy,
                        feats_val,
                        w_val,
                        bias.is_some(),
                        rulebook,
                    )?;
                    if self.nodes[feats.0].requires_grad {
                        store.accumulate(&self.ctx, *feats, df)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                    if let (Some(bid), Some(db_t)) = (bias, db) {
                        if self.nodes[bid.0].requires_grad {
                            store.accumulate(&self.ctx, *bid, db_t)?;
                        }
                    }
                }
                OpRecord::BinaryBroadcast { a, b, a_val, b_val, op } => {
                    let (da, db) = binary_broadcast_bwd(&self.ctx, &dy, a_val, b_val, *op)?;
                    if self.nodes[a.0].requires_grad {
                        store.accumulate(&self.ctx, *a, da)?;
                    }
                    if self.nodes[b.0].requires_grad {
                        store.accumulate(&self.ctx, *b, db)?;
                    }
                }
                OpRecord::UnaryMath { x, x_val, op } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = unary_math_bwd(&self.ctx, &dy, x_val, *op)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::WhereSelect { x, y, mask } => {
                    let (dx, dy_in) = where_select_bwd(&self.ctx, &dy, mask)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[y.0].requires_grad {
                        store.accumulate(&self.ctx, *y, dy_in)?;
                    }
                }
                OpRecord::MaskedFill { x, mask } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = masked_fill(&self.ctx, &dy, mask, 0.0)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::TrilTriu { x, diagonal, upper } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = tril_triu(&self.ctx, &dy, *diagonal, *upper)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::SumMeanDim { x, in_dims, dim, is_mean } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = sum_mean_dim_bwd(&self.ctx, &dy, in_dims, *dim, *is_mean)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::MaxMinDim { x, in_dims, dim, indices } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = max_min_dim_bwd(&self.ctx, &dy, indices, in_dims, *dim)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::VarDim { x, x_val, dim, unbiased } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = var_dim_bwd(&self.ctx, &dy, x_val, *dim, *unbiased)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::LogSumExpDim { x, x_val, lse_val, dim } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = logsumexp_dim_bwd(&self.ctx, &dy, x_val, lse_val, *dim)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::CumSumDim { x, dim } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = cumsum_dim(&self.ctx, &dy, *dim, true)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::TopKDim { x, in_dims, dim, indices } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = scatter_add_dim(&self.ctx, in_dims, *dim, indices, &dy)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::PermuteNd { x, inv_perm } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = permute_nd(&self.ctx, &dy, inv_perm)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::CatDim { inputs, dim } => {
                    let mut off = 0usize;
                    for &(nid, len) in inputs {
                        if self.nodes[nid.0].requires_grad {
                            let part = slice_dim(&self.ctx, &dy, *dim, off, off + len)?;
                            store.accumulate(&self.ctx, nid, part)?;
                        }
                        off += len;
                    }
                }
                OpRecord::StackDim { inputs, orig_dims, dim } => {
                    for (i, &nid) in inputs.iter().enumerate() {
                        if self.nodes[nid.0].requires_grad {
                            let part = slice_dim(&self.ctx, &dy, *dim, i, i + 1)?.reshape(orig_dims)?;
                            store.accumulate(&self.ctx, nid, part)?;
                        }
                    }
                }
                OpRecord::SliceDim { x, in_dims, dim, start, end } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = slice_dim_bwd(&self.ctx, &dy, in_dims, *dim, *start, *end)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::GatherDim { x, in_dims, dim, indices } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = scatter_add_dim(&self.ctx, in_dims, *dim, indices, &dy)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::ScatterAddDim { src, dim, indices } => {
                    if self.nodes[src.0].requires_grad {
                        let dsrc = gather_dim(&self.ctx, &dy, *dim, indices)?;
                        store.accumulate(&self.ctx, *src, dsrc)?;
                    }
                }
                OpRecord::IndexSelect { x, in_dims, dim, indices } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = index_select_bwd(&self.ctx, &dy, indices, in_dims, *dim)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::PReLU { x, w, x_val, w_val } => {
                    let (dx, dw) = prelu_bwd(&self.ctx, &dy, x_val, w_val)?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w.0].requires_grad {
                        store.accumulate(&self.ctx, *w, dw)?;
                    }
                }
                OpRecord::LogSoftmax { x, y_val } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = log_softmax_bwd(&self.ctx, &dy, y_val)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::GeGlu { gate, up, gate_val, up_val } => {
                    let (dg, du) = geglu_bwd(&self.ctx, &dy, gate_val, up_val)?;
                    if self.nodes[gate.0].requires_grad {
                        store.accumulate(&self.ctx, *gate, dg)?;
                    }
                    if self.nodes[up.0].requires_grad {
                        store.accumulate(&self.ctx, *up, du)?;
                    }
                }
                OpRecord::Interpolate2d { x, in_dims, mode, align_corners } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = interpolate_2d_bwd(&self.ctx, &dy, in_dims, *mode, *align_corners)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Pad2d { x, in_dims, pad, mode } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = pad_2d_bwd(&self.ctx, &dy, in_dims, *pad, *mode)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::GroupedDropout { x, group_size, p, seed } => {
                    if self.nodes[x.0].requires_grad {
                        let dx = grouped_dropout(&self.ctx, &dy, *group_size, *p, *seed)?;
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                }
                OpRecord::Msa2SparseAttn {
                    q,
                    kv_shared,
                    q_val,
                    kv_val,
                    o_val,
                    lse_val,
                    topk_blocks,
                    d_r,
                    block_tokens,
                } => {
                    let (dq, dkv) = msa2_shared_kv_sparse_attn_bwd(
                        &self.ctx,
                        q_val,
                        kv_val,
                        o_val,
                        lse_val,
                        &dy,
                        topk_blocks,
                        *d_r,
                        *block_tokens,
                    )?;
                    if self.nodes[q.0].requires_grad {
                        store.accumulate(&self.ctx, *q, dq)?;
                    }
                    if self.nodes[kv_shared.0].requires_grad {
                        store.accumulate(&self.ctx, *kv_shared, dkv)?;
                    }
                }
                OpRecord::SpectralConv2d {
                    x,
                    w_re,
                    w_im,
                    x_val,
                    w_re_val,
                    w_im_val,
                    modes_h,
                    modes_w,
                } => {
                    let (dx, dwr, dwi) = spectral_conv2d_bwd(
                        &self.ctx,
                        &dy,
                        x_val,
                        w_re_val,
                        w_im_val,
                        *modes_h,
                        *modes_w,
                    )?;
                    if self.nodes[x.0].requires_grad {
                        store.accumulate(&self.ctx, *x, dx)?;
                    }
                    if self.nodes[w_re.0].requires_grad {
                        store.accumulate(&self.ctx, *w_re, dwr)?;
                    }
                    if self.nodes[w_im.0].requires_grad {
                        store.accumulate(&self.ctx, *w_im, dwi)?;
                    }
                }
                OpRecord::HashGridEncode {
                    table,
                    coords_val,
                    cfg,
                } => {
                    if self.nodes[table.0].requires_grad {
                        let dtab = hash_grid_encode_bwd(&self.ctx, coords_val, &dy, *cfg)?;
                        store.accumulate(&self.ctx, *table, dtab)?;
                    }
                }
                OpRecord::GaussianSplatRasterize {
                    means2d,
                    conics,
                    colors,
                    opacities,
                    means2d_val,
                    conics_val,
                    colors_val,
                    opacities_val,
                    bg_rgb,
                    height,
                    width,
                } => {
                    let dy_h = dy.to_vec::<f32>(&self.ctx)?;
                    let m2_h = means2d_val.to_vec::<f32>(&self.ctx)?;
                    let cn_h = conics_val.to_vec::<f32>(&self.ctx)?;
                    let col_h = colors_val.to_vec::<f32>(&self.ctx)?;
                    let op_h = opacities_val.to_vec::<f32>(&self.ctx)?;
                    let (dm2, dcn, dcol, dop) = gaussian_splat_rasterize_bwd(
                        &dy_h, &m2_h, &cn_h, &col_h, &op_h, *bg_rgb, *height, *width,
                    );
                    let n = op_h.len() as i64;
                    if self.nodes[means2d.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 2], &dm2)?;
                        store.accumulate(&self.ctx, *means2d, g)?;
                    }
                    if self.nodes[conics.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 3], &dcn)?;
                        store.accumulate(&self.ctx, *conics, g)?;
                    }
                    if self.nodes[colors.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(&self.ctx, &[n, 3], &dcol)?;
                        store.accumulate(&self.ctx, *colors, g)?;
                    }
                    if self.nodes[opacities.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(&self.ctx, &[n], &dop)?;
                        store.accumulate(&self.ctx, *opacities, g)?;
                    }
                }
                OpRecord::NerfVolumeRender {
                    sigmas,
                    rgbs,
                    sigmas_val,
                    rgbs_val,
                    deltas,
                    n_rays,
                    n_samples,
                    bg_rgb,
                } => {
                    let dy_h = dy.to_vec::<f32>(&self.ctx)?;
                    let sig_h = sigmas_val.to_vec::<f32>(&self.ctx)?;
                    let rgb_h = rgbs_val.to_vec::<f32>(&self.ctx)?;
                    let (dsig, dcol) = nerf_volume_render_bwd(
                        &dy_h, &sig_h, &rgb_h, deltas, *n_rays, *n_samples, *bg_rgb,
                    );
                    if self.nodes[sigmas.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(
                            &self.ctx,
                            &tensor_dims_i64(sigmas_val),
                            &dsig,
                        )?;
                        store.accumulate(&self.ctx, *sigmas, g)?;
                    }
                    if self.nodes[rgbs.0].requires_grad {
                        let g = DenseTensor::from_f32_slice(
                            &self.ctx,
                            &tensor_dims_i64(rgbs_val),
                            &dcol,
                        )?;
                        store.accumulate(&self.ctx, *rgbs, g)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn tensor_dims_i64(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}
