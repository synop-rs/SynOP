//! L1 Special-Domain Compute Primitives (`synop-compute::special_domain_ops`).
//!
//! Fills the L1 compute gap between `synop-opschema` domain specifications and L3 special models:
//! 1. **SNN Event-Driven**: `BitPacked1` skip-zero `bitpacked_spike_matmul`, 4-surrogate
//!    `lif_step_ex`/`lif_step_ex_bwd` (Hard/Soft reset + learnable beta), and e-prop/STDP
//!    `eligibility_trace_update`.
//! 2. **Spectral & Audio**: Arbitrary-N Cooley-Tukey/Bluestein `fft_1d`/`ifft_1d`, separable
//!    `fft_2d`/`ifft_2d`, `spectral_conv2d_fwd`/`bwd` (2D FNO), `stft`/`istft` (Hann/Hamming/
//!    Blackman COLA overlap-add), and `mel_filterbank_matrix`/`log_mel_spectrogram`.
//! 3. **Temporal Scan, DP & TTT**: Blelloch tree-parallel `parallel_associative_scan` (+ backward),
//!    `log_semiring_dp_scan` (LogSumExp / MaxPlus Viterbi), and `ttt_linear_inner_step` (TTT/Titans).
//!
//! Zero external crates; all ops work seamlessly on CPU and accept device tensors via canonical
//! host-bridge when CUDA kernels are queued in `CUDA_UNVERIFIED_DEBT.txt`.

use synop_hal::DeviceKind;

use crate::tensor::{ComputeContext, DenseTensor};

mod cuda_src;
mod scan_ttt;
mod snn;
mod spectral;

pub use cuda_src::SPECIAL_DOMAIN_CUDA_SRC;
pub use scan_ttt::{
    log_semiring_dp_scan, parallel_associative_scan, parallel_associative_scan_bwd,
    ttt_linear_inner_step, LogSemiringMode,
};
pub use snn::{
    bitpacked_spike_matmul, eligibility_trace_update, lif_step_ex, lif_step_ex_bwd,
    pack_spikes_bitpacked1, unpack_spikes_bitpacked1, SpikeResetMode, SurrogateGradKind,
};
pub use spectral::{
    fft_1d, fft_2d, istft, log_mel_spectrogram, make_window, mel_filterbank_matrix,
    spectral_conv2d_bwd, spectral_conv2d_fwd, stft, WindowKind, C64,
};

#[inline]
fn is_cuda_ctx(ctx: &ComputeContext) -> bool {
    ctx.device().handle().kind == DeviceKind::CUDA
}

#[inline]
fn tensor_dims(t: &DenseTensor) -> Vec<usize> {
    let r = t.rank();
    let d = t.dims();
    d[..r].to_vec()
}

#[inline]
fn to_i64_dims(dims: &[usize]) -> Vec<i64> {
    dims.iter().map(|&d| d as i64).collect()
}
