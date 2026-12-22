use synop_compute::{
    bitpacked_spike_matmul, eligibility_trace_update, pack_spikes_bitpacked1, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, SurrogateGradKind,
};

use crate::layers::SplitMix64;
use crate::module::{join_param_path, Module};

// ============================================================================
// 4. Event-Driven BitPacked1 Spike Linear (`BitPackedSpikeLinear`)
// ============================================================================

/// Event-driven linear layer that compresses presynaptic binary spikes to 1-bit `BitPacked1`
/// (32x HBM savings) and executes add-only skip-zero `bitpacked_spike_matmul`.
pub struct BitPackedSpikeLinear {
    pub in_features: usize,
    pub out_features: usize,
    /// Weight stored as `[in_features, out_features]` for cache-contiguous row accumulation on active spikes.
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
}

impl BitPackedSpikeLinear {
    pub fn new(
        ctx: &ComputeContext,
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let std = (1.0 / (in_features as f32)).sqrt();
        let w_data: Vec<f32> = (0..in_features * out_features)
            .map(|_| rng.next_normal(std))
            .collect();
        let weight = DenseTensor::from_f32_slice(
            ctx,
            &[in_features as i64, out_features as i64],
            &w_data,
        )?;
        let bias = if with_bias {
            Some(DenseTensor::zeros_f32(ctx, &[out_features as i64])?)
        } else {
            None
        };
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    /// Forward pass returning `(output [M, out_features], active_spike_count, spike_density)`.
    pub fn forward_events(
        &self,
        ctx: &ComputeContext,
        spikes: &DenseTensor,
    ) -> ComputeResult<(DenseTensor, usize, f32)> {
        let r = spikes.rank();
        let d = spikes.dims();
        if r != 2 || d[1] != self.in_features {
            return Err(ComputeError::InvalidArgument(
                "BitPackedSpikeLinear: expected 2D spikes [M, in_features]",
            ));
        }
        let m = d[0];
        let sh = spikes.to_vec::<f32>(ctx)?;
        let packed = pack_spikes_bitpacked1(&sh, m, self.in_features)?;
        let (mut y, active) =
            bitpacked_spike_matmul(ctx, &packed, m, self.in_features, &self.weight)?;
        if let Some(ref b) = self.bias {
            let mut yh = y.to_vec::<f32>(ctx)?;
            let bh = b.to_vec::<f32>(ctx)?;
            for row in 0..m {
                for j in 0..self.out_features {
                    yh[row * self.out_features + j] += bh[j];
                }
            }
            y = DenseTensor::from_f32_slice(
                ctx,
                &[m as i64, self.out_features as i64],
                &yh,
            )?;
        }
        let density = (active as f32) / ((m * self.in_features).max(1) as f32);
        Ok((y, active, density))
    }
}

impl Module for BitPackedSpikeLinear {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.weight];
        if let Some(ref b) = self.bias {
            p.push(b);
        }
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.weight];
        if let Some(ref mut b) = self.bias {
            p.push(b);
        }
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![(join_param_path(prefix, "weight"), &self.weight)];
        if let Some(ref b) = self.bias {
            p.push((join_param_path(prefix, "bias"), b));
        }
        p
    }
}

// ============================================================================
// 5. Online 3-Factor e-prop Layer (`EpropLinear`) & Pair-Based STDP (`StdpSynapse`)
// ============================================================================

/// Biologically plausible e-prop spiking linear layer (Bellec et al. 2020):
/// maintains local presynaptic & eligibility traces and updates weights online using only
/// instantaneous broadcast learning signals (`O(1)` memory in sequence length, zero BPTT).
pub struct EpropLinear {
    pub in_features: usize,
    pub out_features: usize,
    /// Weight `[in_features, out_features]`.
    pub weight: Vec<f32>,
    pub beta_mem: f32,
    pub decay_elig: f32,
    pub threshold: f32,
    pub surrogate: SurrogateGradKind,
    pub surrogate_alpha: f32,
    pub v_mem: Vec<f32>,
    pub e_pre: Vec<f32>,
    pub elig: Vec<f32>,
    pub dw_accum: Vec<f32>,
}

impl EpropLinear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        beta_mem: f32,
        threshold: f32,
        rng: &mut SplitMix64,
    ) -> Self {
        let std = (1.0 / (in_features as f32)).sqrt();
        let weight: Vec<f32> = (0..in_features * out_features)
            .map(|_| rng.next_normal(std))
            .collect();
        Self {
            in_features,
            out_features,
            weight,
            beta_mem,
            decay_elig: beta_mem,
            threshold,
            surrogate: SurrogateGradKind::Triangular,
            surrogate_alpha: 0.5,
            v_mem: vec![0.0; out_features],
            e_pre: vec![0.0; in_features],
            elig: vec![0.0; in_features * out_features],
            dw_accum: vec![0.0; in_features * out_features],
        }
    }

    pub fn reset_state(&mut self) {
        self.v_mem.fill(0.0);
        self.e_pre.fill(0.0);
        self.elig.fill(0.0);
        self.dw_accum.fill(0.0);
    }

    /// Runs one online timestep: computes spikes + pseudo-derivatives and updates eligibility
    /// traces with broadcast `learning_signal` (`dL / ds_post`).
    pub fn step_and_accumulate(
        &mut self,
        x_pre: &[f32],
        learning_signal: Option<&[f32]>,
    ) -> ComputeResult<Vec<f32>> {
        if x_pre.len() != self.in_features {
            return Err(ComputeError::InvalidArgument("EpropLinear: x_pre length mismatch"));
        }
        let mut spikes = vec![0.0f32; self.out_features];
        let mut pseudo = vec![0.0f32; self.out_features];

        for j in 0..self.out_features {
            let mut cur = 0.0f32;
            for i in 0..self.in_features {
                if x_pre[i] != 0.0 {
                    cur += x_pre[i] * self.weight[i * self.out_features + j];
                }
            }
            let vp = self.beta_mem * self.v_mem[j] + cur;
            let s = if vp >= self.threshold { 1.0 } else { 0.0 };
            self.v_mem[j] = vp - s * self.threshold;
            spikes[j] = s;
            pseudo[j] = self.surrogate.derivative(vp - self.threshold, self.surrogate_alpha);
        }

        let zeros;
        let ls = match learning_signal {
            Some(sig) => sig,
            None => {
                zeros = vec![0.0f32; self.out_features];
                &zeros
            }
        };
        eligibility_trace_update(
            &mut self.e_pre,
            &mut self.elig,
            &mut self.dw_accum,
            x_pre,
            &pseudo,
            ls,
            self.beta_mem,
            self.decay_elig,
        )?;
        Ok(spikes)
    }

    /// Applies accumulated e-prop gradient `w -= lr * dw_accum` and zeroes the accumulator.
    pub fn apply_online_update(&mut self, lr: f32) {
        for (w, g) in self.weight.iter_mut().zip(self.dw_accum.iter_mut()) {
            *w -= lr * *g;
            *g = 0.0;
        }
    }
}

/// Pair-based Spike-Timing-Dependent Plasticity (`STDP`) synapse array.
/// Pre-before-post spikes trigger LTP (`+a_plus * x_pre`); post-before-pre triggers LTD (`-a_minus * x_post`).
pub struct StdpSynapse {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: Vec<f32>,
    pub trace_pre: Vec<f32>,
    pub trace_post: Vec<f32>,
    pub decay_pre: f32,
    pub decay_post: f32,
    pub a_plus: f32,
    pub a_minus: f32,
    pub w_min: f32,
    pub w_max: f32,
}

impl StdpSynapse {
    pub fn new(
        in_features: usize,
        out_features: usize,
        init_weight: f32,
        decay_pre: f32,
        decay_post: f32,
        a_plus: f32,
        a_minus: f32,
    ) -> Self {
        Self {
            in_features,
            out_features,
            weight: vec![init_weight; in_features * out_features],
            trace_pre: vec![0.0; in_features],
            trace_post: vec![0.0; out_features],
            decay_pre,
            decay_post,
            a_plus,
            a_minus,
            w_min: 0.0,
            w_max: 2.0,
        }
    }

    pub fn update(&mut self, s_pre: &[f32], s_post: &[f32]) -> ComputeResult<()> {
        if s_pre.len() != self.in_features || s_post.len() != self.out_features {
            return Err(ComputeError::InvalidArgument("StdpSynapse::update: length mismatch"));
        }
        for i in 0..self.in_features {
            self.trace_pre[i] = self.decay_pre * self.trace_pre[i] + s_pre[i];
        }
        for j in 0..self.out_features {
            self.trace_post[j] = self.decay_post * self.trace_post[j] + s_post[j];
        }
        for i in 0..self.in_features {
            let pre_s = s_pre[i] > 0.5;
            let pre_t = self.trace_pre[i];
            let row = i * self.out_features;
            for j in 0..self.out_features {
                let mut dw = 0.0f32;
                if s_post[j] > 0.5 {
                    dw += self.a_plus * pre_t; // LTP: pre before post
                }
                if pre_s {
                    dw -= self.a_minus * self.trace_post[j]; // LTD: post before pre
                }
                if dw != 0.0 {
                    self.weight[row + j] = (self.weight[row + j] + dw).clamp(self.w_min, self.w_max);
                }
            }
        }
        Ok(())
    }
}

