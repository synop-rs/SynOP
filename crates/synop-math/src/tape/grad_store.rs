use synop_compute::{
    ActivationOp, AelifParams, BinaryBroadcastOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor, HashGridConfig, InterpolateMode, MutKey, PadMode, SurrogateGradKind,
    TensorMutAssign, UnaryMathOp, VoxelRulebook, add,
};
#[cfg(doc)]
use super::Tape;

/// Dense topological node index inside a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

/// Reverse-mode boundary VJP callback registered on a [`Tape`] via [`Tape::register_boundary`].
///
/// Receives the active [`ComputeContext`] and upstream cotangent `grad_out`, and returns one
/// input gradient tensor per registered input node (in matching order and shape).
pub type BoundaryVjpFn = Box<
    dyn Fn(&ComputeContext, &DenseTensor) -> ComputeResult<Vec<DenseTensor>> + Send + Sync,
>;

/// Differentiable tensor handle recorded on a [`Tape`].
#[derive(Clone)]
pub struct TrackedTensor {
    pub(super) id: NodeId,
    pub(super) data: DenseTensor,
    pub(super) requires_grad: bool,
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

pub(super) enum OpRecord {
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
        rulebook: Box<VoxelRulebook>,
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
    /// Universal differentiable operator boundary (quadrature/Leibniz, ODE adjoint, IFT,
    /// activation checkpointing, or distributed multi-GPU stage boundary).
    CustomVjp {
        inputs: Vec<NodeId>,
        input_shapes: Vec<Vec<usize>>,
        vjp: BoundaryVjpFn,
        tag: &'static str,
        /// Optional first-class calculus operator metadata (`DefiniteIntegral`,
        /// `VariableBoundIntegral`, `OdeSolve`) for engine inspection and policy control.
        calculus: Option<crate::calculus_op::CalculusMeta>,
    },
}

pub(super) struct TapeNode {
    pub(super) requires_grad: bool,
    pub(super) op: OpRecord,
}

/// Accumulated reverse-mode gradients indexed by `NodeId`.
pub struct GradStore {
    pub(super) grads: Vec<Option<DenseTensor>>,
}

impl GradStore {
    pub fn get(&self, t: &TrackedTensor) -> Option<&DenseTensor> {
        self.grads.get(t.id.0).and_then(|g| g.as_ref())
    }

    pub fn get_by_id(&self, id: NodeId) -> Option<&DenseTensor> {
        self.grads.get(id.0).and_then(|g| g.as_ref())
    }

    pub(super) fn accumulate(
        &mut self,
        ctx: &ComputeContext,
        target: NodeId,
        grad: DenseTensor,
    ) -> ComputeResult<()> {
        match self.grads[target.0].take() {
            Some(existing) => {
                // Zero-allocation in-place accumulation when uniquely owned & mutable (PyTorch `add_` parity).
                // Automatically uses CoW if shared, and falls back to functional `add` if immutable or mixed dtype.
                let updated = if !existing.is_immutable() && existing.dtype() == grad.dtype() {
                    let res = MutKey::enter_region(|key| {
                        existing
                            .into_access()
                            .in_mut_scope(key, |m| m.add_assign(ctx, &grad))
                    });
                    match res {
                        Ok((acc, ())) => acc.into_inner(),
                        Err(_) => {
                            return Err(ComputeError::InvalidArgument(
                                "GradStore::accumulate: in-place gradient accumulation failed",
                            ));
                        }
                    }
                } else {
                    add(ctx, &existing, &grad)?
                };
                self.grads[target.0] = Some(updated);
            }
            None => {
                self.grads[target.0] = Some(grad);
            }
        }
        Ok(())
    }
}

pub(super) fn tensor_dims_i64(t: &DenseTensor) -> Vec<i64> {
    let d = t.dims();
    (0..t.rank()).map(|i| d[i] as i64).collect()
}
