use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_nn::{
    BirkhoffProjector, Conv1d, Conv2d, Embedding, GroupNorm, LayerNorm, Linear,
    ManifoldHyperConnection, RaonHelmertRadialProjector, RmsNorm, SinkhornKnoppProjector,
    SplitMix64, UnaryModule, build_helmert_basis as rust_build_helmert_basis,
};

use crate::{NativeTensor, compute_err, cpu_ctx};
use crate::autograd::{NativeTape, NativeTrackedTensor};
use crate::foundation::parse_quant_scheme;

// ============================================================================
// Core Neural Layers
// ============================================================================

#[napi]
pub struct NativeLinearTrainOutput {
    pub(super) output: synop_autograd::TrackedTensor,
    pub(super) leaves: Vec<synop_autograd::TrackedTensor>,
}

#[napi]
impl NativeLinearTrainOutput {
    #[napi]
    pub fn output(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.output.clone(),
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
pub struct NativeLinear {
    inner: Linear,
}

#[napi]
impl NativeLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let inner = if bias.unwrap_or(true) {
            Linear::new_with_bias(&ctx, in_features as usize, out_features as usize, &mut rng)
        } else {
            Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
        }
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn in_features(&self) -> u32 {
        self.inner.in_features as u32
    }
    #[napi(getter)]
    pub fn out_features(&self) -> u32 {
        self.inner.out_features as u32
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi]
    pub fn bias(&self) -> Option<NativeTensor> {
        self.inner
            .bias
            .as_ref()
            .cloned()
            .map(NativeTensor::from_inner)
    }
    #[napi]
    pub fn set_weight(&mut self, weight: &NativeTensor) -> Result<()> {
        self.inner.weight = weight.tensor_ref()?.clone();
        Ok(())
    }
    #[napi]
    pub fn set_bias(&mut self, bias: Option<&NativeTensor>) -> Result<()> {
        self.inner.bias = match bias {
            Some(b) => Some(b.tensor_ref()?.clone()),
            None => None,
        };
        Ok(())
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
    #[napi]
    pub fn forward_train(
        &self,
        tape: &mut NativeTape,
        x: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output: y, leaves })
    }
    #[napi]
    pub fn quantize_block(&self, scheme: String) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let sc = parse_quant_scheme(&scheme)?;
        Ok(Self {
            inner: self.inner.quantize_block(&ctx, sc).map_err(compute_err)?,
        })
    }
}

#[napi]
pub struct NativeEmbedding {
    inner: Embedding,
}

#[napi]
impl NativeEmbedding {
    #[napi(constructor)]
    pub fn new(vocab_size: u32, d_model: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Embedding::new(&ctx, vocab_size as usize, d_model as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi]
    pub fn forward(&self, ids: Vec<u32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let id_t =
            DenseTensor::from_slice::<u32>(&ctx, &[ids.len() as i64], &ids).map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_infer(&ctx, &id_t).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeRmsNorm {
    inner: RmsNorm,
}

#[napi]
impl NativeRmsNorm {
    #[napi(constructor)]
    pub fn new(d_model: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RmsNorm::new(&ctx, d_model as usize, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi(getter)]
    pub fn eps(&self) -> f64 {
        self.inner.eps as f64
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
    #[napi]
    pub fn forward_train(
        &self,
        tape: &mut NativeTape,
        x: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output: y, leaves })
    }
}

#[napi]
pub struct NativeLayerNorm {
    inner: LayerNorm,
}

#[napi]
impl NativeLayerNorm {
    #[napi(constructor)]
    pub fn new(normalized_shape: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LayerNorm::new(&ctx, normalized_shape as usize, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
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
pub struct NativeGroupNorm {
    inner: GroupNorm,
}

#[napi]
impl NativeGroupNorm {
    #[napi(constructor)]
    pub fn new(num_groups: u32, num_channels: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: GroupNorm::new(
                &ctx,
                num_groups as usize,
                num_channels as usize,
                eps.unwrap_or(1e-5) as f32,
            )
            .map_err(compute_err)?,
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
pub struct NativeConv1d {
    inner: Conv1d,
}

#[napi]
impl NativeConv1d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: u32,
        stride: Option<u32>,
        padding: Option<u32>,
        dilation: Option<u32>,
        groups: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Conv1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                kernel_size as usize,
                stride.unwrap_or(1) as usize,
                padding.unwrap_or(0) as usize,
                dilation.unwrap_or(1) as usize,
                groups.unwrap_or(1) as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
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
pub struct NativeConv2d {
    inner: Conv2d,
}

#[napi]
impl NativeConv2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        dilation: Option<Vec<u32>>,
        groups: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let st = stride.unwrap_or_else(|| vec![1, 1]);
        let pd = padding.unwrap_or_else(|| vec![0, 0]);
        let dl = dilation.unwrap_or_else(|| vec![1, 1]);
        if kernel_size.len() != 2 || st.len() != 2 || pd.len() != 2 || dl.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                "kernel/stride/padding/dilation must have length 2",
            ));
        }
        Ok(Self {
            inner: Conv2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                [kernel_size[0] as usize, kernel_size[1] as usize],
                [st[0] as usize, st[1] as usize],
                [pd[0] as usize, pd[1] as usize],
                [dl[0] as usize, dl[1] as usize],
                groups.unwrap_or(1) as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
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

// ============================================================================
// Birkhoff Polytope & Raon Helmert Radial Projection (mHC)
// ============================================================================

#[napi]
pub fn nn_build_helmert_basis(n: u32) -> Result<Float32Array> {
    Ok(Float32Array::new(
        rust_build_helmert_basis(n as usize).map_err(compute_err)?,
    ))
}

#[napi(object)]
pub struct RaonDetailedProjection {
    pub h: Float32Array,
    pub phi: Float32Array,
    pub e: Float32Array,
    pub rho: f64,
    pub gamma: f64,
}

#[napi]
pub struct NativeRaonHelmertRadialProjector {
    inner: RaonHelmertRadialProjector,
}

#[napi]
impl NativeRaonHelmertRadialProjector {
    #[napi(constructor)]
    pub fn new(num_branches: u32, eta: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: RaonHelmertRadialProjector::new(
                num_branches as usize,
                eta.unwrap_or(0.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn method_name(&self) -> String {
        self.inner.method_name().to_string()
    }
    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }
    #[napi(getter)]
    pub fn param_len(&self) -> u32 {
        self.inner.param_len() as u32
    }
    #[napi(getter)]
    pub fn eta(&self) -> f64 {
        self.inner.eta() as f64
    }
    #[napi]
    pub fn helmert_q(&self) -> Float32Array {
        Float32Array::new(self.inner.helmert_q().to_vec())
    }
    #[napi]
    pub fn project(&self, z_params: Float32Array) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.project(z_params.as_ref()).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn project_detailed(
        &self,
        z_params: Float32Array,
        eta_override: Option<f64>,
    ) -> Result<RaonDetailedProjection> {
        let (h, phi, e, rho, gamma) = self
            .inner
            .project_detailed(z_params.as_ref(), eta_override.map(|v| v as f32))
            .map_err(compute_err)?;
        Ok(RaonDetailedProjection {
            h: Float32Array::new(h),
            phi: Float32Array::new(phi),
            e: Float32Array::new(e),
            rho: rho as f64,
            gamma: gamma as f64,
        })
    }
}

#[napi]
pub struct NativeSinkhornKnoppProjector {
    inner: SinkhornKnoppProjector,
}

#[napi]
impl NativeSinkhornKnoppProjector {
    #[napi(constructor)]
    pub fn new(num_branches: u32, iters: Option<u32>) -> Result<Self> {
        Ok(Self {
            inner: SinkhornKnoppProjector::new(
                num_branches as usize,
                iters.unwrap_or(20) as usize,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn method_name(&self) -> String {
        self.inner.method_name().to_string()
    }
    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }
    #[napi(getter)]
    pub fn param_len(&self) -> u32 {
        self.inner.param_len() as u32
    }
    #[napi]
    pub fn project(&self, params: Float32Array) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.project(params.as_ref()).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeManifoldHyperConnection {
    inner: ManifoldHyperConnection,
}

#[napi]
impl NativeManifoldHyperConnection {
    #[napi(factory)]
    pub fn raon_helmert(
        num_branches: u32,
        eta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_raon_helmert(
                num_branches as usize,
                eta.unwrap_or(0.0) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(factory)]
    pub fn sinkhorn(num_branches: u32, iters: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_sinkhorn(
                num_branches as usize,
                iters.unwrap_or(20) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn mixing_matrix(&self) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.mixing_matrix().map_err(compute_err)?,
        ))
    }
}
