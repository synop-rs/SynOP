use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{AelifParams, DenseTensor};
use synop_nn::{
    AelifNeuron, AlifNeuron, GatV2Conv, GcnConv, GinConv, GraphBatch, GraphSageConv,
    GraphTransformerGpsBlock, LifNeuron, PlifNeuron, SplitMix64,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::{parse_reset_mode, parse_scatter_reduce, parse_surrogate};

// ============================================================================
// Graph Neural Networks & Neuromorphic SNN & Embodied
// ============================================================================

#[napi]
pub struct NativeGraphBatch {
    pub(super) inner: GraphBatch,
}

#[napi]
impl NativeGraphBatch {
    #[napi(constructor)]
    pub fn new(
        num_nodes: u32,
        edge_src: Vec<u32>,
        edge_dst: Vec<u32>,
        node_graph_id: Option<Vec<u32>>,
        num_graphs: Option<u32>,
    ) -> Self {
        let nn = num_nodes as usize;
        Self {
            inner: GraphBatch {
                num_nodes: nn,
                edge_src: edge_src.into_iter().map(|i| i as usize).collect(),
                edge_dst: edge_dst.into_iter().map(|i| i as usize).collect(),
                edge_attr: None,
                edge_type: None,
                node_graph_id: node_graph_id
                    .map(|v| v.into_iter().map(|i| i as usize).collect())
                    .unwrap_or_else(|| vec![0; nn]),
                num_graphs: num_graphs.unwrap_or(1).max(1) as usize,
            },
        }
    }
    #[napi(getter)]
    pub fn num_nodes(&self) -> u32 {
        self.inner.num_nodes as u32
    }
    #[napi(getter)]
    pub fn num_edges(&self) -> u32 {
        self.inner.edge_src.len() as u32
    }
    #[napi]
    pub fn set_edge_attr(&mut self, edge_attr: &NativeTensor) -> Result<()> {
        self.inner.edge_attr = Some(edge_attr.tensor_ref()?.clone());
        Ok(())
    }
    #[napi]
    pub fn set_edge_type(&mut self, edge_type: Vec<u32>) {
        self.inner.edge_type = Some(edge_type.into_iter().map(|t| t as usize).collect());
    }
}

#[napi]
pub struct NativeGcnConv {
    inner: GcnConv,
}
#[napi]
impl NativeGcnConv {
    #[napi(constructor)]
    pub fn new(in_features: u32, out_features: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GcnConv::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        x: &NativeTensor,
        edge_src: &NativeTensor,
        edge_dst: &NativeTensor,
        edge_weight: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(
                    &ctx,
                    x.tensor_ref()?,
                    edge_src.tensor_ref()?,
                    edge_dst.tensor_ref()?,
                    edge_weight.tensor_ref()?,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGatV2Conv {
    inner: GatV2Conv,
}
#[napi]
impl NativeGatV2Conv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_head_dim: u32,
        num_heads: u32,
        neg_slope: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GatV2Conv::new(
                &ctx,
                in_dim as usize,
                out_head_dim as usize,
                num_heads as usize,
                neg_slope.unwrap_or(0.2) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGraphSageConv {
    inner: GraphSageConv,
}
#[napi]
impl NativeGraphSageConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_dim: u32,
        agg: Option<String>,
        l2_normalize: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GraphSageConv::new(
                &ctx,
                in_dim as usize,
                out_dim as usize,
                parse_scatter_reduce(agg.as_deref().unwrap_or("mean"))?,
                l2_normalize.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGinConv {
    inner: GinConv,
}
#[napi]
impl NativeGinConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        hidden_dim: u32,
        out_dim: u32,
        init_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GinConv::new(
                &ctx,
                in_dim as usize,
                hidden_dim as usize,
                out_dim as usize,
                init_eps.unwrap_or(0.0) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGraphTransformerGpsBlock {
    inner: GraphTransformerGpsBlock,
}
#[napi]
impl NativeGraphTransformerGpsBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_size: u32,
        num_heads: u32,
        ffn_hidden: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GraphTransformerGpsBlock::new(
                &ctx,
                hidden_size as usize,
                num_heads as usize,
                ffn_hidden.unwrap_or(hidden_size * 2) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_graph(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeLifNeuron {
    inner: LifNeuron,
}
#[napi]
impl NativeLifNeuron {
    #[napi(constructor)]
    pub fn new(beta: Option<f64>, threshold: Option<f64>, surrogate_alpha: Option<f64>) -> Self {
        Self {
            inner: LifNeuron {
                beta: beta.unwrap_or(0.9) as f32,
                threshold: threshold.unwrap_or(1.0) as f32,
                surrogate_alpha: surrogate_alpha.unwrap_or(2.0) as f32,
            },
        }
    }
    #[napi]
    pub fn step(&self, x: &NativeTensor, v_prev: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (sp, vn) = self
            .inner
            .step_infer(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(sp),
            NativeTensor::from_inner(vn),
        ])
    }
}

#[napi]
pub struct NativePlifSequenceResult {
    spikes: Vec<DenseTensor>,
    final_v: DenseTensor,
}

#[napi]
impl NativePlifSequenceResult {
    #[napi]
    pub fn spikes(&self) -> Vec<NativeTensor> {
        self.spikes
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }
    #[napi]
    pub fn final_v(&self) -> NativeTensor {
        NativeTensor::from_inner(self.final_v.clone())
    }
}

#[napi]
pub struct NativePlifNeuron {
    inner: PlifNeuron,
}
#[napi]
impl NativePlifNeuron {
    #[napi(constructor)]
    pub fn new(
        num_neurons: u32,
        init_beta: Option<f64>,
        threshold: Option<f64>,
        surrogate: Option<String>,
        surrogate_alpha: Option<f64>,
        reset_mode: Option<String>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PlifNeuron::new(
                &ctx,
                num_neurons as usize,
                init_beta.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                parse_surrogate(surrogate.as_deref().unwrap_or("fast_sigmoid"))?,
                surrogate_alpha.unwrap_or(4.0) as f32,
                parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step(&self, x: &NativeTensor, v_prev: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, vp) = self
            .inner
            .step(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(vp),
        ])
    }
    #[napi]
    pub fn effective_betas(&self) -> Result<Float32Array> {
        let ctx = cpu_ctx()?;
        Ok(Float32Array::new(
            self.inner.effective_betas(&ctx).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_sequence(
        &self,
        inputs: Vec<&NativeTensor>,
    ) -> Result<NativePlifSequenceResult> {
        let ctx = cpu_ctx()?;
        let mut owned = Vec::with_capacity(inputs.len());
        for t in &inputs {
            owned.push(t.tensor_ref()?.clone());
        }
        let (spikes, final_v, _, _) = self
            .inner
            .forward_sequence(&ctx, &owned)
            .map_err(compute_err)?;
        Ok(NativePlifSequenceResult { spikes, final_v })
    }
}

#[napi]
pub struct NativeAlifNeuron {
    inner: AlifNeuron,
}
#[napi]
impl NativeAlifNeuron {
    #[napi(constructor)]
    pub fn new(
        beta_mem: Option<f64>,
        rho_adapt: Option<f64>,
        base_threshold: Option<f64>,
        beta_adapt: Option<f64>,
        reset_mode: Option<String>,
    ) -> Result<Self> {
        Ok(Self {
            inner: AlifNeuron::new(
                beta_mem.unwrap_or(0.9) as f32,
                rho_adapt.unwrap_or(0.95) as f32,
                base_threshold.unwrap_or(1.0) as f32,
                beta_adapt.unwrap_or(0.2) as f32,
                parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?,
            ),
        })
    }
    #[napi]
    pub fn step(
        &self,
        x: &NativeTensor,
        v_prev: &NativeTensor,
        a_prev: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, an, th) = self
            .inner
            .step(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?, a_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(an),
            NativeTensor::from_inner(th),
        ])
    }
}

#[napi]
pub struct NativeAelifNeuron {
    inner: AelifNeuron,
}
#[napi]
impl NativeAelifNeuron {
    #[napi(constructor)]
    pub fn new(
        num_neurons: u32,
        preset: Option<String>,
        surrogate: Option<String>,
        surrogate_alpha: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let p = match preset
            .as_deref()
            .unwrap_or("adapting")
            .to_ascii_lowercase()
            .as_str()
        {
            "adapting" | "regular_spiking" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown AELIF preset '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: AelifNeuron::new(
                &ctx,
                num_neurons as usize,
                p,
                parse_surrogate(surrogate.as_deref().unwrap_or("fast_sigmoid"))?,
                surrogate_alpha.unwrap_or(4.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step(
        &self,
        current: &NativeTensor,
        v_prev: &NativeTensor,
        w_prev: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, wn, vp) = self
            .inner
            .step(&ctx, current.tensor_ref()?, v_prev.tensor_ref()?, w_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(wn),
            NativeTensor::from_inner(vp),
        ])
    }
}
