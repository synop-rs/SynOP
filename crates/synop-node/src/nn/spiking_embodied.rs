use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, BitPackedSpikeLinear, ContinuousActionHead, EpropLinear,
    IzhikevichNeuron, NoopParamOverlay, SpikformerBlock, SpikformerConfig, SplitMix64,
    StdpSynapse,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

#[napi(object)]
pub struct IzhikevichInitState {
    pub v: Float32Array,
    pub u: Float32Array,
}

#[napi(object)]
pub struct IzhikevichStepResult {
    pub spikes: Float32Array,
    pub v: Float32Array,
    pub u: Float32Array,
}

#[napi]
pub struct NativeIzhikevichNeuron {
    inner: IzhikevichNeuron,
}
#[napi]
impl NativeIzhikevichNeuron {
    #[napi(factory)]
    pub fn regular_spiking() -> Self {
        Self {
            inner: IzhikevichNeuron::regular_spiking(),
        }
    }
    #[napi(factory)]
    pub fn fast_spiking() -> Self {
        Self {
            inner: IzhikevichNeuron::fast_spiking(),
        }
    }
    #[napi(factory)]
    pub fn chattering() -> Self {
        Self {
            inner: IzhikevichNeuron::chattering(),
        }
    }
    #[napi]
    pub fn init_state(&self, n: u32) -> IzhikevichInitState {
        let (v, u) = self.inner.init_state(n as usize);
        IzhikevichInitState {
            v: Float32Array::new(v),
            u: Float32Array::new(u),
        }
    }
    #[napi]
    pub fn step(
        &self,
        i_ext: Float32Array,
        v: Float32Array,
        u: Float32Array,
    ) -> Result<IzhikevichStepResult> {
        let mut v_vec = v.as_ref().to_vec();
        let mut u_vec = u.as_ref().to_vec();
        let sp = self
            .inner
            .step(i_ext.as_ref(), &mut v_vec, &mut u_vec)
            .map_err(compute_err)?;
        Ok(IzhikevichStepResult {
            spikes: Float32Array::new(sp),
            v: Float32Array::new(v_vec),
            u: Float32Array::new(u_vec),
        })
    }
}

#[napi]
pub struct NativeSpikformerBlock {
    inner: SpikformerBlock,
}
#[napi]
impl NativeSpikformerBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: u32,
        num_heads: u32,
        ffn_hidden: Option<u32>,
        num_timesteps: Option<u32>,
        beta: Option<f64>,
        threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = SpikformerConfig {
            hidden_size: hidden_size as usize,
            num_heads: num_heads as usize,
            ffn_hidden: ffn_hidden.unwrap_or(hidden_size * 2) as usize,
            num_timesteps: num_timesteps.unwrap_or(4) as usize,
            beta: beta.unwrap_or(0.9) as f32,
            threshold: threshold.unwrap_or(1.0) as f32,
        };
        Ok(Self {
            inner: SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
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
pub struct NativeBitPackedEventsResult {
    output: DenseTensor,
    active_events: u32,
    density: f64,
}

#[napi]
impl NativeBitPackedEventsResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }
    #[napi(getter)]
    pub fn active_events(&self) -> u32 {
        self.active_events
    }
    #[napi(getter)]
    pub fn density(&self) -> f64 {
        self.density
    }
}

#[napi]
pub struct NativeBitPackedSpikeLinear {
    inner: BitPackedSpikeLinear,
}
#[napi]
impl NativeBitPackedSpikeLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: BitPackedSpikeLinear::new(
                &ctx,
                in_features as usize,
                out_features as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, spikes: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let (y, _active, _density) = self
            .inner
            .forward_events(&ctx, spikes.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(y))
    }
    #[napi]
    pub fn forward_events(&self, spikes: &NativeTensor) -> Result<NativeBitPackedEventsResult> {
        let ctx = cpu_ctx()?;
        let (output, active, density) = self
            .inner
            .forward_events(&ctx, spikes.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeBitPackedEventsResult {
            output,
            active_events: active as u32,
            density: density as f64,
        })
    }
}

#[napi]
pub struct NativeEpropLinear {
    inner: EpropLinear,
}
#[napi]
impl NativeEpropLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        beta_mem: Option<f64>,
        threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Self {
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Self {
            inner: EpropLinear::new(
                in_features as usize,
                out_features as usize,
                beta_mem.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                &mut rng,
            ),
        }
    }
    #[napi]
    pub fn step_and_accumulate(
        &mut self,
        x_pre: Float32Array,
        learning_signal: Option<Float32Array>,
    ) -> Result<Float32Array> {
        let ls = learning_signal.as_ref().map(|a| a.as_ref());
        Ok(Float32Array::new(
            self.inner
                .step_and_accumulate(x_pre.as_ref(), ls)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeStdpSynapse {
    inner: StdpSynapse,
}
#[napi]
impl NativeStdpSynapse {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        init_weight: Option<f64>,
        decay_pre: Option<f64>,
        decay_post: Option<f64>,
        a_plus: Option<f64>,
        a_minus: Option<f64>,
    ) -> Self {
        Self {
            inner: StdpSynapse::new(
                in_features as usize,
                out_features as usize,
                init_weight.unwrap_or(0.5) as f32,
                decay_pre.unwrap_or(0.9) as f32,
                decay_post.unwrap_or(0.9) as f32,
                a_plus.unwrap_or(0.01) as f32,
                a_minus.unwrap_or(0.01) as f32,
            ),
        }
    }
    #[napi]
    pub fn update(&mut self, s_pre: Float32Array, s_post: Float32Array) -> Result<()> {
        self.inner
            .update(s_pre.as_ref(), s_post.as_ref())
            .map_err(compute_err)
    }
    #[napi]
    pub fn weight(&self) -> Float32Array {
        Float32Array::new(self.inner.weight.clone())
    }
}

#[napi]
pub struct NativeActionConditionedDynamics {
    inner: ActionConditionedDynamics,
}
#[napi]
impl NativeActionConditionedDynamics {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_latent: u32,
        d_action: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        with_reward_head: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = ActionConditionedDynamicsConfig {
            d_latent: d_latent as usize,
            d_action: d_action as usize,
            d_cond: d_cond as usize,
            n_heads: n_heads as usize,
            d_ff: d_ff.unwrap_or(d_latent * 2) as usize,
            with_reward_head: with_reward_head.unwrap_or(true),
            norm_eps: 1e-5,
        };
        Ok(Self {
            inner: ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step_dynamics(
        &self,
        latent: &NativeTensor,
        action: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (next_z, rew) = self
            .inner
            .step_dynamics_with_overlay(
                &ctx,
                latent.tensor_ref()?,
                action.tensor_ref()?,
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        let mut out = vec![NativeTensor::from_inner(next_z)];
        if let Some(r) = rew {
            out.push(NativeTensor::from_inner(r));
        }
        Ok(out)
    }
}

#[napi]
pub struct NativeContinuousActionHead {
    inner: ContinuousActionHead,
}
#[napi]
impl NativeContinuousActionHead {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_cond: u32,
        d_hidden: u32,
        horizon: u32,
        action_dim: u32,
        mode: Option<String>,
        limit: Option<f64>,
        max_delta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let m = match mode
            .as_deref()
            .unwrap_or("direct")
            .to_ascii_lowercase()
            .as_str()
        {
            "direct" | "direct_regression" => ActionHeadMode::DirectRegression,
            "flow" | "flow_velocity" => ActionHeadMode::FlowVelocity,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown action mode '{other}'"),
                ))
            }
        };
        let safety = ActionSafetyConfig::symmetric(
            action_dim as usize,
            limit.unwrap_or(1.0) as f32,
            max_delta.map(|d| d as f32),
        )
        .map_err(compute_err)?;
        Ok(Self {
            inner: ContinuousActionHead::new(
                &ctx,
                d_cond as usize,
                d_hidden as usize,
                horizon as usize,
                action_dim as usize,
                m,
                safety,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_action_with_overlay(
                    &ctx,
                    cond.tensor_ref()?,
                    None,
                    None,
                    None,
                    "",
                    &NoopParamOverlay,
                )
                .map_err(compute_err)?,
        ))
    }
}
