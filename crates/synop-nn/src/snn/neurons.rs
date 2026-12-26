use synop_compute::{
    aelif_step, aelif_step_bwd, lif_step_ex, lif_step_ex_bwd, AelifParams, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, SpikeResetMode, SurrogateGradKind,
};

use synop_math::sigmoid_f32;
use crate::module::{join_param_path, Module};

// ============================================================================
// 1. Parametric LIF (`PlifNeuron`) — Learnable Per-Neuron Membrane Decay
// ============================================================================

/// Output tuple `(spike_train, final_v, v_prev_hist, v_pre_hist)` of [`PlifNeuron::forward_sequence`].
pub type PlifSequenceOutput = (Vec<DenseTensor>, DenseTensor, Vec<DenseTensor>, Vec<DenseTensor>);

/// Output tuple `(spikes, v_final, w_final, v_prev_hist, v_pre_hist)` of [`AelifNeuron::forward_sequence`].
pub type AelifSequenceOutput = (
    Vec<DenseTensor>,
    DenseTensor,
    DenseTensor,
    Vec<DenseTensor>,
    Vec<DenseTensor>,
);

/// Parametric Leaky Integrate-and-Fire neuron with learnable `beta_logit` per neuron.
pub struct PlifNeuron {
    pub num_neurons: usize,
    pub beta_logit: DenseTensor,
    pub threshold: f32,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    pub reset_mode: SpikeResetMode,
}

impl PlifNeuron {
    pub fn new(
        ctx: &ComputeContext,
        num_neurons: usize,
        init_beta: f32,
        threshold: f32,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
        reset_mode: SpikeResetMode,
    ) -> ComputeResult<Self> {
        let clamped = init_beta.clamp(1e-4, 1.0 - 1e-4);
        let logit = (clamped / (1.0 - clamped)).ln();
        let beta_logit =
            DenseTensor::from_f32_slice(ctx, &[num_neurons as i64], &vec![logit; num_neurons])?;
        Ok(Self {
            num_neurons,
            beta_logit,
            threshold,
            surrogate,
            surrogate_alpha,
            reset_mode,
        })
    }

    pub fn effective_betas(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        let logits = self.beta_logit.to_vec::<f32>(ctx)?;
        Ok(logits.into_iter().map(sigmoid_f32).collect())
    }

    /// Runs a single timestep `(x, v_prev) -> (spikes, v_next, v_pre)`.
    pub fn step(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        v_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
        let betas = self.effective_betas(ctx)?;
        lif_step_ex(ctx, x, v_prev, &betas, &[self.threshold], self.reset_mode)
    }

    /// Runs a full temporal unroll over `inputs: &[DenseTensor]` (`T` steps of `[B, N]`),
    /// returning `(spike_train, final_v, v_prev_hist, v_pre_hist)` for BPTT or rate readout.
    pub fn forward_sequence(
        &self,
        ctx: &ComputeContext,
        inputs: &[DenseTensor],
    ) -> ComputeResult<PlifSequenceOutput> {
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument("PlifNeuron::forward_sequence: empty inputs"));
        }
        let r = inputs[0].rank();
        let d = inputs[0].dims();
        let i64_d: Vec<i64> = d[..r].iter().map(|&v| v as i64).collect();
        let mut v = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut spikes = Vec::with_capacity(inputs.len());
        let mut v_prevs = Vec::with_capacity(inputs.len());
        let mut v_pres = Vec::with_capacity(inputs.len());
        for x in inputs {
            let (s, vn, vp) = self.step(ctx, x, &v)?;
            v_prevs.push(v);
            v_pres.push(vp);
            spikes.push(s);
            v = vn;
        }
        Ok((spikes, v, v_prevs, v_pres))
    }

    /// BPTT backward across a sequence of `T` steps; returns `(d_inputs, d_beta_logit)`.
    pub fn backward_sequence(
        &self,
        ctx: &ComputeContext,
        d_spikes: &[DenseTensor],
        v_prevs: &[DenseTensor],
        v_pres: &[DenseTensor],
    ) -> ComputeResult<(Vec<DenseTensor>, Vec<f32>)> {
        let t_len = d_spikes.len();
        if t_len == 0 || v_prevs.len() != t_len || v_pres.len() != t_len {
            return Err(ComputeError::InvalidArgument("PlifNeuron::backward_sequence: length mismatch"));
        }
        let betas = self.effective_betas(ctx)?;
        let r = d_spikes[0].rank();
        let d = d_spikes[0].dims();
        let i64_d: Vec<i64> = d[..r].iter().map(|&v| v as i64).collect();
        let mut dv_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut d_inputs = Vec::with_capacity(t_len);
        let mut d_beta_total = vec![0.0f32; self.num_neurons];

        for t in (0..t_len).rev() {
            let (dx, dv_prev, db) = lif_step_ex_bwd(
                ctx,
                &d_spikes[t],
                &dv_next,
                &v_prevs[t],
                &v_pres[t],
                &betas,
                &[self.threshold],
                self.surrogate,
                self.surrogate_alpha,
                self.reset_mode,
            )?;
            for (acc, &g) in d_beta_total.iter_mut().zip(db.iter()) {
                *acc += g;
            }
            d_inputs.push(dx);
            dv_next = dv_prev;
        }
        d_inputs.reverse();
        // Chain rule through beta = sigmoid(beta_logit): d_logit = d_beta * beta * (1 - beta)
        for (i, g) in d_beta_total.iter_mut().enumerate() {
            let b = betas[i];
            *g *= b * (1.0 - b);
        }
        Ok((d_inputs, d_beta_total))
    }
}

impl Module for PlifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.beta_logit]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.beta_logit]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "beta_logit"), &self.beta_logit)]
    }
}

// ============================================================================
// 2. Adaptive LIF (`AlifNeuron`, LSNN — Bellec et al. 2018)
// ============================================================================

/// Adaptive-threshold LIF neuron (`A_t = base_thresh + beta_adapt * a_t`, `a_{t+1} = rho * a_t + s_t`)
/// enabling working memory across hundreds of timesteps without explicit recurrent gates.
#[derive(Debug, Clone)]
pub struct AlifNeuron {
    pub beta_mem: f32,
    pub rho_adapt: f32,
    pub base_threshold: f32,
    pub beta_adapt: f32,
    pub reset_mode: SpikeResetMode,
}

impl AlifNeuron {
    pub const fn new(
        beta_mem: f32,
        rho_adapt: f32,
        base_threshold: f32,
        beta_adapt: f32,
        reset_mode: SpikeResetMode,
    ) -> Self {
        Self {
            beta_mem,
            rho_adapt,
            base_threshold,
            beta_adapt,
            reset_mode,
        }
    }

    /// Advances `(v_prev, a_prev)` by one timestep given current `x`, returning
    /// `(spikes, v_next, a_next, effective_threshold)`.
    pub fn step(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        v_prev: &DenseTensor,
        a_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
        let r = x.rank();
        let dims = x.dims();
        let i64_d: Vec<i64> = dims[..r].iter().map(|&v| v as i64).collect();
        let xh = x.to_vec::<f32>(ctx)?;
        let vh = v_prev.to_vec::<f32>(ctx)?;
        let ah = a_prev.to_vec::<f32>(ctx)?;
        let n = xh.len();
        if vh.len() != n || ah.len() != n {
            return Err(ComputeError::InvalidArgument("AlifNeuron::step: state length mismatch"));
        }
        let mut s_out = vec![0.0f32; n];
        let mut v_out = vec![0.0f32; n];
        let mut a_out = vec![0.0f32; n];
        let mut th_out = vec![0.0f32; n];

        for i in 0..n {
            let th = self.base_threshold + self.beta_adapt * ah[i];
            let vp = self.beta_mem * vh[i] + xh[i];
            let s = if vp >= th { 1.0f32 } else { 0.0f32 };
            let vn = match self.reset_mode {
                SpikeResetMode::SubtractSoft => vp - s * th,
                SpikeResetMode::ZeroHard => vp * (1.0 - s),
            };
            s_out[i] = s;
            v_out[i] = vn;
            a_out[i] = self.rho_adapt * ah[i] + s;
            th_out[i] = th;
        }
        Ok((
            DenseTensor::from_f32_slice(ctx, &i64_d, &s_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &v_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &a_out)?,
            DenseTensor::from_f32_slice(ctx, &i64_d, &th_out)?,
        ))
    }
}

impl Module for AlifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

// ============================================================================
// 3. Izhikevich Biological Spiking Neuron (RS / IB / CH / FS Presets)
// ============================================================================

/// Canonical Izhikevich (2003) 2D cortical spiking neuron model (two 0.5 ms Euler sub-steps per ms).
#[derive(Debug, Clone, Copy)]
pub struct IzhikevichNeuron {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub dt_ms: f32,
}

impl IzhikevichNeuron {
    /// Regular Spiking (excitatory cortical pyramidal neuron).
    pub const fn regular_spiking() -> Self {
        Self { a: 0.02, b: 0.2, c: -65.0, d: 8.0, dt_ms: 1.0 }
    }
    /// Intrinsically Bursting cortical neuron.
    pub const fn intrinsically_bursting() -> Self {
        Self { a: 0.02, b: 0.2, c: -55.0, d: 4.0, dt_ms: 1.0 }
    }
    /// Chattering high-frequency bursting neuron.
    pub const fn chattering() -> Self {
        Self { a: 0.02, b: 0.2, c: -50.0, d: 2.0, dt_ms: 1.0 }
    }
    /// Fast Spiking (inhibitory interneuron).
    pub const fn fast_spiking() -> Self {
        Self { a: 0.1, b: 0.2, c: -65.0, d: 2.0, dt_ms: 1.0 }
    }

    pub fn init_state(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let v = vec![self.c; n];
        let u = vec![self.b * self.c; n];
        (v, u)
    }

    /// Advances `(v, u)` in-place given input current `i_ext` and returns binary spikes `{0.0, 1.0}`.
    pub fn step(&self, i_ext: &[f32], v: &mut [f32], u: &mut [f32]) -> ComputeResult<Vec<f32>> {
        let n = i_ext.len();
        if v.len() != n || u.len() != n {
            return Err(ComputeError::InvalidArgument("IzhikevichNeuron::step: length mismatch"));
        }
        let mut spikes = vec![0.0f32; n];
        let half_dt = 0.5 * self.dt_ms;
        for idx in 0..n {
            let mut vi = v[idx];
            let mut ui = u[idx];
            let cur = i_ext[idx];
            // Two half-steps for numerical stability as in Izhikevich (2003).
            vi += half_dt * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + cur);
            vi += half_dt * (0.04 * vi * vi + 5.0 * vi + 140.0 - ui + cur);
            ui += self.dt_ms * self.a * (self.b * vi - ui);
            if vi >= 30.0 {
                spikes[idx] = 1.0;
                vi = self.c;
                ui += self.d;
            }
            v[idx] = vi;
            u[idx] = ui;
        }
        Ok(spikes)
    }
}

impl Module for IzhikevichNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

// ============================================================================
// 8. Adaptive Exponential LIF (`AelifNeuron` / AdEx + `AelifSpikingBlock`)
// ============================================================================

/// Adaptive Exponential Leaky Integrate-and-Fire neuron (AdEx / AELIF, Brette & Gerstner 2005)
/// backed by L1 `aelif_step` (CUDA + CPU) and analytical 2D coupled `(V, w)` surrogate backward.
pub struct AelifNeuron {
    pub num_neurons: usize,
    pub params: AelifParams,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    /// Optional learnable per-neuron current gain scaling `I_eff = I * gain`.
    pub input_gain: DenseTensor,
}

impl AelifNeuron {
    pub fn new(
        ctx: &ComputeContext,
        num_neurons: usize,
        params: AelifParams,
        surrogate: SurrogateGradKind,
        surrogate_alpha: f32,
    ) -> ComputeResult<Self> {
        let input_gain =
            DenseTensor::from_f32_slice(ctx, &[num_neurons as i64], &vec![1.0f32; num_neurons])?;
        Ok(Self {
            num_neurons,
            params,
            surrogate,
            surrogate_alpha,
            input_gain,
        })
    }

    pub fn adapting(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::adapting(), SurrogateGradKind::Atan, 2.0)
    }

    pub fn bursting(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::bursting(), SurrogateGradKind::FastSigmoid, 4.0)
    }

    pub fn tonic(ctx: &ComputeContext, num_neurons: usize) -> ComputeResult<Self> {
        Self::new(ctx, num_neurons, AelifParams::tonic(), SurrogateGradKind::SuperSpike, 4.0)
    }

    pub fn step(
        &self,
        ctx: &ComputeContext,
        current: &DenseTensor,
        v_prev: &DenseTensor,
        w_prev: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
        aelif_step(ctx, current, v_prev, w_prev, self.params)
    }

    /// Runs a full temporal unroll over `inputs` (`T` steps of `[B, N]`).
    /// Returns `(spikes, v_final, w_final, v_prev_hist, v_pre_hist)`.
    pub fn forward_sequence(
        &self,
        ctx: &ComputeContext,
        inputs: &[DenseTensor],
    ) -> ComputeResult<AelifSequenceOutput> {
        if inputs.is_empty() {
            return Err(ComputeError::InvalidArgument("AelifNeuron::forward_sequence: empty inputs"));
        }
        let r = inputs[0].rank();
        let i64_d: Vec<i64> = inputs[0].dims()[..r].iter().map(|&v| v as i64).collect();
        let mut v = DenseTensor::from_f32_slice(
            ctx,
            &i64_d,
            &vec![self.params.e_leak; inputs[0].numel()],
        )?;
        let mut w = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut spikes = Vec::with_capacity(inputs.len());
        let mut v_prevs = Vec::with_capacity(inputs.len());
        let mut v_pres = Vec::with_capacity(inputs.len());

        for x in inputs {
            let (s, vn, wn, vp) = self.step(ctx, x, &v, &w)?;
            v_prevs.push(v);
            v_pres.push(vp);
            spikes.push(s);
            v = vn;
            w = wn;
        }
        Ok((spikes, v, w, v_prevs, v_pres))
    }

    /// Coupled 2D `(V, w)` BPTT backward across `T` steps; returns `d_inputs`.
    pub fn backward_sequence(
        &self,
        ctx: &ComputeContext,
        d_spikes: &[DenseTensor],
        v_prevs: &[DenseTensor],
        v_pres: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let t_len = d_spikes.len();
        if t_len == 0 || v_prevs.len() != t_len || v_pres.len() != t_len {
            return Err(ComputeError::InvalidArgument("AelifNeuron::backward_sequence: length mismatch"));
        }
        let r = d_spikes[0].rank();
        let i64_d: Vec<i64> = d_spikes[0].dims()[..r].iter().map(|&v| v as i64).collect();
        let mut dv_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut dw_next = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let mut d_inputs = Vec::with_capacity(t_len);

        for t in (0..t_len).rev() {
            let (dx, dv_prev, dw_prev) = aelif_step_bwd(
                ctx,
                &d_spikes[t],
                &dv_next,
                &dw_next,
                &v_prevs[t],
                &v_pres[t],
                self.params,
                self.surrogate,
                self.surrogate_alpha,
            )?;
            d_inputs.push(dx);
            dv_next = dv_prev;
            dw_next = dw_prev;
        }
        d_inputs.reverse();
        Ok(d_inputs)
    }
}

impl Module for AelifNeuron {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        vec![&self.input_gain]
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        vec![&mut self.input_gain]
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        vec![(join_param_path(prefix, "input_gain"), &self.input_gain)]
    }
}

