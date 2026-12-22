use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_autograd::{NodeId, Tape, TrackedTensor};
use synop_compute::DenseTensor;

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::common::{
    NativeGradStore, NativeLifStepResult, NativeTrackedTensor, TapeLossNode, parse_pair_usize,
    parse_reduction,
};

#[napi]
pub struct NativeTape {
    pub(crate) inner: Tape,
}

#[napi]
impl NativeTape {
    #[napi(constructor)]
    pub fn new() -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: Tape::new(ctx),
        })
    }

    #[napi]
    pub fn leaf(
        &mut self,
        tensor: &NativeTensor,
        requires_grad: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .leaf(tensor.tensor_ref()?.clone(), requires_grad.unwrap_or(true)),
        })
    }

    #[napi]
    pub fn add(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.add(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sub(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sub(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn mul(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.mul(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn div(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.div(&a.inner, &b.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn scale(&mut self, x: &NativeTrackedTensor, factor: f64) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .scale(&x.inner, factor as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn matmul(
        &mut self,
        a: &NativeTrackedTensor,
        b: &NativeTrackedTensor,
        transpose_b: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .matmul(&a.inner, &b.inner, transpose_b.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn add_bias(
        &mut self,
        x: &NativeTrackedTensor,
        bias: &NativeTrackedTensor,
        axis: u32,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .add_bias(&x.inner, &bias.inner, axis as usize)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn reshape(
        &mut self,
        x: &NativeTrackedTensor,
        new_dims: Vec<i64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .reshape(&x.inner, &new_dims)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn permute(
        &mut self,
        x: &NativeTrackedTensor,
        perm: Vec<u32>,
    ) -> Result<NativeTrackedTensor> {
        let p: Vec<usize> = perm.into_iter().map(|d| d as usize).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.permute(&x.inner, &p).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn cat(
        &mut self,
        tensors: Vec<&NativeTrackedTensor>,
        dim: u32,
    ) -> Result<NativeTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.cat(&refs, dim as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn stack(
        &mut self,
        tensors: Vec<&NativeTrackedTensor>,
        dim: u32,
    ) -> Result<NativeTrackedTensor> {
        let refs: Vec<&TrackedTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(NativeTrackedTensor {
            inner: self.inner.stack(&refs, dim as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sum_dim(
        &mut self,
        x: &NativeTrackedTensor,
        dim: u32,
        keepdim: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .sum_dim(&x.inner, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn mean_dim(
        &mut self,
        x: &NativeTrackedTensor,
        dim: u32,
        keepdim: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .mean_dim(&x.inner, dim as usize, keepdim.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn rmsnorm(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .rmsnorm(&x.inner, &w.inner, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn layernorm(
        &mut self,
        x: &NativeTrackedTensor,
        gamma: &NativeTrackedTensor,
        beta: &NativeTrackedTensor,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .layernorm(&x.inner, &gamma.inner, &beta.inner, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn groupnorm(
        &mut self,
        x: &NativeTrackedTensor,
        gamma: &NativeTrackedTensor,
        beta: &NativeTrackedTensor,
        num_groups: u32,
        eps: Option<f64>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .groupnorm(
                    &x.inner,
                    &gamma.inner,
                    &beta.inner,
                    num_groups as usize,
                    eps.unwrap_or(1e-5) as f32,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn softmax(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.softmax(&x.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn log_softmax(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.log_softmax(&x.inner).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn swiglu(
        &mut self,
        gate: &NativeTrackedTensor,
        up: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .swiglu(&gate.inner, &up.inner)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn sdpa(
        &mut self,
        q: &NativeTrackedTensor,
        k: &NativeTrackedTensor,
        v: &NativeTrackedTensor,
        is_causal: Option<bool>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .sdpa(&q.inner, &k.inner, &v.inner, is_causal.unwrap_or(false))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        bias: Option<&NativeTrackedTensor>,
        stride: Option<u32>,
        padding: Option<u32>,
        dilation: Option<u32>,
        groups: Option<u32>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .conv1d(
                    &x.inner,
                    &w.inner,
                    bias.map(|b| &b.inner),
                    stride.unwrap_or(1) as usize,
                    padding.unwrap_or(0) as usize,
                    dilation.unwrap_or(1) as usize,
                    groups.unwrap_or(1) as usize,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        x: &NativeTrackedTensor,
        w: &NativeTrackedTensor,
        bias: Option<&NativeTrackedTensor>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        dilation: Option<Vec<u32>>,
        groups: Option<u32>,
    ) -> Result<NativeTrackedTensor> {
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => [1, 1],
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        let d = match dilation {
            Some(ref v) => parse_pair_usize(v, "dilation")?,
            None => [1, 1],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .conv2d(
                    &x.inner,
                    &w.inner,
                    bias.map(|b| &b.inner),
                    s,
                    p,
                    d,
                    groups.unwrap_or(1) as usize,
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn max_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<NativeTrackedTensor> {
        let k = parse_pair_usize(&kernel, "kernel")?;
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => k,
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .max_pool2d(&x.inner, k, s, p)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn avg_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<NativeTrackedTensor> {
        let k = parse_pair_usize(&kernel, "kernel")?;
        let s = match stride {
            Some(ref v) => parse_pair_usize(v, "stride")?,
            None => k,
        };
        let p = match padding {
            Some(ref v) => parse_pair_usize(v, "padding")?,
            None => [0, 0],
        };
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .avg_pool2d(&x.inner, k, s, p)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn adaptive_avg_pool2d(
        &mut self,
        x: &NativeTrackedTensor,
        out_hw: Vec<u32>,
    ) -> Result<NativeTrackedTensor> {
        let hw = parse_pair_usize(&out_hw, "out_hw")?;
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .adaptive_avg_pool2d(&x.inner, hw)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn lif_step(
        &mut self,
        x: &NativeTrackedTensor,
        v_prev: &NativeTrackedTensor,
        beta: Option<f64>,
        threshold: Option<f64>,
        surrogate_alpha: Option<f64>,
    ) -> Result<NativeLifStepResult> {
        let (spikes, v_next) = self
            .inner
            .lif_step(
                &x.inner,
                &v_prev.inner,
                beta.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                surrogate_alpha.unwrap_or(2.0) as f32,
            )
            .map_err(compute_err)?;
        Ok(NativeLifStepResult { spikes, v_next })
    }

    #[napi]
    pub fn ssm_scan(
        &mut self,
        x: &NativeTrackedTensor,
        a: &NativeTrackedTensor,
        b_in: &NativeTrackedTensor,
        c_out: &NativeTrackedTensor,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .ssm_scan(&x.inner, &a.inner, &b_in.inner, &c_out.inner)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn dropout(
        &mut self,
        x: &NativeTrackedTensor,
        p: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .dropout(
                    &x.inner,
                    p.unwrap_or(0.1) as f32,
                    seed.map_or(42u64, |b| b.get_u64().1),
                )
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn relu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.relu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn gelu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.gelu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn silu(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.silu(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sigmoid(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sigmoid(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn tanh(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.tanh(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn exp(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.exp(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn log(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.log(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sqrt(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sqrt(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn abs(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.abs(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn neg(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.neg(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn sin(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.sin(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn cos(&mut self, x: &NativeTrackedTensor) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self.inner.cos(&x.inner).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn pow_scalar(&mut self, x: &NativeTrackedTensor, p: f64) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .pow_scalar(&x.inner, p as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn clamp(
        &mut self,
        x: &NativeTrackedTensor,
        lo: f64,
        hi: f64,
    ) -> Result<NativeTrackedTensor> {
        Ok(NativeTrackedTensor {
            inner: self
                .inner
                .clamp(&x.inner, lo as f32, hi as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn cross_entropy_loss(
        &mut self,
        logits: &NativeTrackedTensor,
        targets: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .cross_entropy_loss(&logits.inner, targets.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn nll_loss(
        &mut self,
        log_probs: &NativeTrackedTensor,
        targets: &NativeTensor,
        ignore_index: Option<u32>,
        reduction: Option<String>,
    ) -> Result<TapeLossNode> {
        let red = parse_reduction(reduction.as_deref().unwrap_or("mean"))?;
        let (loss, id) = self
            .inner
            .nll_loss(&log_probs.inner, targets.tensor_ref()?, ignore_index, red)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn mse_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .mse_loss(&pred.inner, target.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn l1_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .l1_loss(&pred.inner, target.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn huber_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
        delta: Option<f64>,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .huber_loss(&pred.inner, target.tensor_ref()?, delta.unwrap_or(1.0) as f32)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn smooth_l1_loss(
        &mut self,
        pred: &NativeTrackedTensor,
        target: &NativeTensor,
        beta: Option<f64>,
        reduction: Option<String>,
    ) -> Result<TapeLossNode> {
        let red = parse_reduction(reduction.as_deref().unwrap_or("mean"))?;
        let (loss, id) = self
            .inner
            .smooth_l1_loss(
                &pred.inner,
                target.tensor_ref()?,
                beta.unwrap_or(1.0) as f32,
                red,
            )
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn bce_with_logits_loss(
        &mut self,
        logits: &NativeTrackedTensor,
        targets: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .bce_with_logits_loss(&logits.inner, targets.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn kl_div_loss(
        &mut self,
        log_probs: &NativeTrackedTensor,
        target_probs: &NativeTensor,
    ) -> Result<TapeLossNode> {
        let (loss, id) = self
            .inner
            .kl_div_loss(&log_probs.inner, target_probs.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(TapeLossNode {
            loss: loss as f64,
            node_id: id.0 as u32,
        })
    }

    #[napi]
    pub fn backward(
        &self,
        root: &NativeTrackedTensor,
        grad_out: Option<&NativeTensor>,
    ) -> Result<NativeGradStore> {
        let ctx = cpu_ctx()?;
        let dy = match grad_out {
            Some(g) => g.tensor_ref()?.clone(),
            None => {
                let shp = root.shape();
                let numel = root.inner.data().numel();
                DenseTensor::from_f32_slice(&ctx, &shp, &vec![1.0f32; numel])
                    .map_err(compute_err)?
            }
        };
        let store = self.inner.backward(&root.inner, dy).map_err(compute_err)?;
        Ok(NativeGradStore { inner: store })
    }

    #[napi]
    pub fn backward_from_loss(&self, loss_id: u32) -> Result<NativeGradStore> {
        let store = self
            .inner
            .backward_from_loss(NodeId(loss_id as usize))
            .map_err(compute_err)?;
        Ok(NativeGradStore { inner: store })
    }
}

// ============================================================================
