use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{AelifParams, DenseTensor};
use synop_nn::{
    AelifSpikingBlock, AttentionResidualConnection, GatedResidualConnection, GlobalGraphPool,
    GruCell, HyperConnection, IdentityCompressor, IdentityProjector, Linear, LstmCell,
    LutTokenCanonicalizer, MpnnEdgeConv, MultiHeadNgramHasher, PortCrossFusionBlock, PortModule,
    RGcnConv, ResidualBlock, ResidualConnection, ResidualStreamState, SplitMix64,
    StandardResidual, TensorPacket, TokenCanonicalizer, UnaryModule, UnaryPortAdapter,
};

use crate::{NativeTensor, compute_err, cpu_ctx};
use crate::autograd::{NativeTape, NativeTrackedTensor};

use super::core_layers::NativeLinearTrainOutput;
use super::graph_and_neurons::NativeGraphBatch;
use super::helpers::parse_scatter_reduce;

#[napi]
pub struct NativeGruCell {
    inner: GruCell,
}

#[napi]
impl NativeGruCell {
    #[napi(constructor)]
    pub fn new(input_size: u32, hidden_size: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GruCell::new(&ctx, input_size as usize, hidden_size as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn hidden_size(&self) -> u32 {
        self.inner.hidden_size as u32
    }

    #[napi]
    pub fn unroll_train(
        &self,
        tape: &mut NativeTape,
        xs: Vec<&NativeTrackedTensor>,
        h0: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let output = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output, leaves })
    }
}

#[napi]
pub struct NativeLstmTrainOutput {
    hn: synop_autograd::TrackedTensor,
    cn: synop_autograd::TrackedTensor,
    leaves: Vec<synop_autograd::TrackedTensor>,
}

#[napi]
impl NativeLstmTrainOutput {
    #[napi]
    pub fn hn(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.hn.clone(),
        }
    }

    #[napi]
    pub fn cn(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.cn.clone(),
        }
    }

    #[napi]
    pub fn leaves(&self) -> Vec<NativeTrackedTensor> {
        self.leaves
            .iter()
            .cloned()
            .map(|inner| NativeTrackedTensor { inner })
            .collect()
    }
}

#[napi]
pub struct NativeLstmCell {
    inner: LstmCell,
}

#[napi]
impl NativeLstmCell {
    #[napi(constructor)]
    pub fn new(input_size: u32, hidden_size: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: LstmCell::new(&ctx, input_size as usize, hidden_size as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn hidden_size(&self) -> u32 {
        self.inner.hidden_size as u32
    }

    #[napi]
    pub fn unroll_train(
        &self,
        tape: &mut NativeTape,
        xs: Vec<&NativeTrackedTensor>,
        h0: &NativeTrackedTensor,
        c0: &NativeTrackedTensor,
    ) -> Result<NativeLstmTrainOutput> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let (hn, cn) = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &c0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLstmTrainOutput { hn, cn, leaves })
    }
}

// ============================================================================
// Residual Connections, Port Adapters, Engram Helpers, GNN & SNN Extensions
// ============================================================================

#[napi]
pub struct NativeStandardResidual {
    inner: StandardResidual,
}

impl Default for NativeStandardResidual {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeStandardResidual {
    #[napi(constructor)]
    pub fn new() -> Self {
        let _ = IdentityCompressor;
        let _ = IdentityProjector::new(1);
        Self {
            inner: StandardResidual,
        }
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::single(x.tensor_ref()?.clone());
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHyperConnection {
    inner: HyperConnection,
}

#[napi]
impl NativeHyperConnection {
    #[napi(constructor)]
    pub fn new(num_branches: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        Ok(Self {
            inner: HyperConnection::new(
                num_branches.unwrap_or(4) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st =
            ResidualStreamState::init_multi_branch(&ctx, x.tensor_ref()?, self.inner.num_branches())
                .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGatedResidualConnection {
    inner: GatedResidualConnection,
}

#[napi]
impl NativeGatedResidualConnection {
    #[napi(constructor)]
    pub fn new(d_model: u32, num_branches: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: GatedResidualConnection::new(
                &ctx,
                d_model as usize,
                num_branches.unwrap_or(4) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st =
            ResidualStreamState::init_multi_branch(&ctx, x.tensor_ref()?, self.inner.num_branches())
                .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAttentionResidualResult {
    output: DenseTensor,
    weights: Vec<f32>,
}

#[napi]
impl NativeAttentionResidualResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn weights(&self) -> Float32Array {
        Float32Array::new(self.weights.clone())
    }
}

#[napi]
pub struct NativeAttentionResidualConnection {
    inner: AttentionResidualConnection,
}

#[napi]
impl NativeAttentionResidualConnection {
    #[napi(factory)]
    pub fn full_attn_res(d_model: u32, seed: Option<BigInt>) -> Self {
        Self {
            inner: AttentionResidualConnection::full_attn_res(
                d_model as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            ),
        }
    }

    #[napi(factory)]
    pub fn block_attn_res(d_model: u32, seed: Option<BigInt>) -> Self {
        Self {
            inner: AttentionResidualConnection::block_attn_res(
                d_model as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            ),
        }
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi]
    pub fn attend_over_depth(
        &self,
        candidates: Vec<&NativeTensor>,
    ) -> Result<NativeAttentionResidualResult> {
        let ctx = cpu_ctx()?;
        let mut refs: Vec<&DenseTensor> = Vec::with_capacity(candidates.len());
        for t in &candidates {
            refs.push(t.tensor_ref()?);
        }
        let (output, weights) = self
            .inner
            .attend_over_depth(&ctx, &refs)
            .map_err(compute_err)?;
        Ok(NativeAttentionResidualResult { output, weights })
    }
}

#[napi]
pub struct NativeResidualBlock {
    inner: ResidualBlock,
}

#[napi]
impl NativeResidualBlock {
    #[napi(constructor)]
    pub fn new(dim: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let lin = Linear::new(&ctx, dim as usize, dim as usize, &mut rng).map_err(compute_err)?;
        Ok(Self {
            inner: ResidualBlock {
                inner: Box::new(lin),
            },
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeUnaryPortAdapter {
    inner: UnaryPortAdapter,
}

#[napi]
impl NativeUnaryPortAdapter {
    #[napi(constructor)]
    pub fn new(in_features: u32, out_features: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let lin = Arc::new(
            Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(compute_err)?,
        );
        Ok(Self {
            inner: UnaryPortAdapter::new(lin),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, x.tensor_ref()?.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| Error::from_reason("UnaryPortAdapter missing output port"))?;
        Ok(NativeTensor::from_inner(y.clone()))
    }
}

#[napi]
pub struct NativePortCrossFusionBlock {
    inner: PortCrossFusionBlock,
}

#[napi]
impl NativePortCrossFusionBlock {
    #[napi(constructor)]
    pub fn new(d_hidden: u32, d_cond: u32, d_out: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let h_proj =
            Linear::new(&ctx, d_hidden as usize, d_out as usize, &mut rng).map_err(compute_err)?;
        let c_proj =
            Linear::new(&ctx, d_cond as usize, d_out as usize, &mut rng).map_err(compute_err)?;
        let o_proj =
            Linear::new(&ctx, d_out as usize, d_out as usize, &mut rng).map_err(compute_err)?;
        Ok(Self {
            inner: PortCrossFusionBlock::new(
                h_proj,
                c_proj,
                o_proj,
                TensorPacket::PORT_HIDDEN,
                TensorPacket::PORT_COND,
                TensorPacket::PORT_OUTPUT,
            ),
        })
    }

    #[napi]
    pub fn forward(&self, hidden: &NativeTensor, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hidden.tensor_ref()?.clone());
        pkt.insert(TensorPacket::PORT_COND, cond.tensor_ref()?.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| Error::from_reason("PortCrossFusionBlock missing output port"))?;
        Ok(NativeTensor::from_inner(y.clone()))
    }
}

#[napi]
pub struct NativeLutTokenCanonicalizer {
    inner: LutTokenCanonicalizer,
}

#[napi]
impl NativeLutTokenCanonicalizer {
    #[napi(factory)]
    pub fn from_vocab_surfaces(surfaces: Vec<String>) -> Self {
        let refs: Vec<&str> = surfaces.iter().map(String::as_str).collect();
        Self {
            inner: LutTokenCanonicalizer::from_vocab_surfaces(&refs),
        }
    }

    #[napi(factory)]
    pub fn identity(vocab_size: u32) -> Self {
        Self {
            inner: LutTokenCanonicalizer::identity(vocab_size as usize),
        }
    }

    #[napi(getter)]
    pub fn unique_canonical_count(&self) -> u32 {
        self.inner.unique_canonical_count() as u32
    }

    #[napi]
    pub fn canonicalize_ids(&self, raw_ids: Vec<u32>) -> Vec<u32> {
        TokenCanonicalizer::canonicalize_ids(&self.inner, &raw_ids)
    }
}

#[napi]
pub struct NativeMultiHeadNgramHasher {
    inner: MultiHeadNgramHasher,
}

#[napi]
impl NativeMultiHeadNgramHasher {
    #[napi(constructor)]
    pub fn new(
        ngram_orders: Option<Vec<u32>>,
        heads_per_order: Option<u32>,
        base_buckets: Option<u32>,
    ) -> Result<Self> {
        let orders: Vec<usize> = ngram_orders
            .unwrap_or_else(|| vec![2, 3])
            .into_iter()
            .map(|o| o as usize)
            .collect();
        Ok(Self {
            inner: MultiHeadNgramHasher::new(
                orders,
                heads_per_order.unwrap_or(2) as usize,
                base_buckets.unwrap_or(128) as usize,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn num_total_heads(&self) -> u32 {
        self.inner.num_total_heads() as u32
    }

    #[napi(getter)]
    pub fn total_entries(&self) -> u32 {
        self.inner.total_entries() as u32
    }

    #[napi]
    pub fn hash_sequence(&self, canonical_ids: Vec<u32>) -> Vec<i32> {
        self.inner.hash_sequence(&canonical_ids)
    }
}

#[napi]
pub struct NativeAelifSpikingBlock {
    inner: AelifSpikingBlock,
}

#[napi]
impl NativeAelifSpikingBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_dim: u32,
        time_steps: Option<u32>,
        preset: Option<String>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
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
            inner: AelifSpikingBlock::new(
                &ctx,
                hidden_dim as usize,
                time_steps.unwrap_or(4) as usize,
                p,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMpnnEdgeConv {
    inner: MpnnEdgeConv,
}

#[napi]
impl NativeMpnnEdgeConv {
    #[napi(constructor)]
    pub fn new(node_dim: u32, edge_dim: u32, out_dim: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: MpnnEdgeConv::new(
                &ctx,
                node_dim as usize,
                edge_dim as usize,
                out_dim as usize,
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
pub struct NativeRGcnConv {
    inner: RGcnConv,
}

#[napi]
impl NativeRGcnConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_dim: u32,
        num_relations: u32,
        num_bases: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: RGcnConv::new(
                &ctx,
                in_dim as usize,
                out_dim as usize,
                num_relations as usize,
                num_bases.unwrap_or(2) as usize,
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
pub struct NativeGlobalGraphPool {
    inner: GlobalGraphPool,
}

#[napi]
impl NativeGlobalGraphPool {
    #[napi(constructor)]
    pub fn new(op: Option<String>) -> Result<Self> {
        Ok(Self {
            inner: GlobalGraphPool::new(parse_scatter_reduce(op.as_deref().unwrap_or("mean"))?),
        })
    }

    #[napi]
    pub fn forward(
        &self,
        node_features: &NativeTensor,
        graph: &NativeGraphBatch,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, node_features.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}
