//! Full-Stack Spiking Neural Network (SNN) & Neuromorphic Learning Modules (`synop-nn::snn`).
//!
//! Built directly on L1 `synop-compute::special_domain_ops`:
//! - [`PlifNeuron`]: Parametric LIF with learnable per-neuron decay `beta = sigmoid(beta_logit)`,
//!   4 surrogate gradient families (`FastSigmoid`/`Atan`/`SuperSpike`/`Triangular`), Hard/Soft reset.
//! - [`AlifNeuron`]: Adaptive-threshold LIF (LSNN, Bellec et al. 2018) for long-horizon temporal memory.
//! - [`IzhikevichNeuron`]: Biological 2D ODE spiking model (RS / IB / CH / FS firing regimes).
//! - [`BitPackedSpikeLinear`]: Event-driven 32x-compressed `BitPacked1` add-only SpikeMatMul layer.
//! - [`EpropLinear`]: Biologically plausible 3-factor online learning (`O(1)` time memory, zero BPTT).
//! - [`StdpSynapse`]: Pair-based Spike-Timing-Dependent Plasticity (LTP/LTD with trace decay).
//! - [`SpikformerBlock`]: Zero-softmax Spike-Driven Self-Attention Transformer block (`PortModule`).

mod neurons;
mod plasticity;
mod blocks;

pub use neurons::{AelifNeuron, AlifNeuron, IzhikevichNeuron, PlifNeuron};
pub use plasticity::{BitPackedSpikeLinear, EpropLinear, StdpSynapse};
pub use blocks::{AelifSpikingBlock, SpikformerBlock, SpikformerConfig};
