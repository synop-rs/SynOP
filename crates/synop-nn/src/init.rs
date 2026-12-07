//! Standard PyTorch Weight Initializers (`torch.nn.init`):
//! `xavier_uniform`, `xavier_normal`, `kaiming_uniform`, `kaiming_normal`,
//! `trunc_normal`, `orthogonal` (real Gram-Schmidt QR), `constant`, `zeros`, `ones`.

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::layers::SplitMix64;

fn compute_fan_in_fan_out(dims: &[i64]) -> (usize, usize) {
    if dims.len() < 2 {
        let n = dims.first().copied().unwrap_or(1).max(1) as usize;
        return (n, n);
    }
    let num_out = dims[0] as usize;
    let num_in = dims[1] as usize;
    let receptive: usize = dims[2..].iter().map(|&d| d as usize).product::<usize>().max(1);
    (num_in * receptive, num_out * receptive)
}

fn numel_of(dims: &[i64]) -> usize {
    dims.iter().map(|&d| d as usize).product()
}

pub fn constant(ctx: &ComputeContext, dims: &[i64], val: f32) -> ComputeResult<DenseTensor> {
    let data = vec![val; numel_of(dims)];
    DenseTensor::from_f32_slice(ctx, dims, &data)
}

pub fn zeros(ctx: &ComputeContext, dims: &[i64]) -> ComputeResult<DenseTensor> {
    constant(ctx, dims, 0.0)
}

pub fn ones(ctx: &ComputeContext, dims: &[i64]) -> ComputeResult<DenseTensor> {
    constant(ctx, dims, 1.0)
}

pub fn xavier_uniform(
    ctx: &ComputeContext,
    dims: &[i64],
    gain: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    let (fan_in, fan_out) = compute_fan_in_fan_out(dims);
    let a = gain * (6.0f32 / (fan_in + fan_out) as f32).sqrt();
    let data: Vec<f32> = (0..numel_of(dims))
        .map(|_| (rng.next_f32_open() * 2.0 - 1.0) * a)
        .collect();
    DenseTensor::from_f32_slice(ctx, dims, &data)
}

pub fn xavier_normal(
    ctx: &ComputeContext,
    dims: &[i64],
    gain: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    let (fan_in, fan_out) = compute_fan_in_fan_out(dims);
    let std = gain * (2.0f32 / (fan_in + fan_out) as f32).sqrt();
    let data = rng.normal_vec(numel_of(dims), std);
    DenseTensor::from_f32_slice(ctx, dims, &data)
}

pub fn kaiming_uniform(
    ctx: &ComputeContext,
    dims: &[i64],
    negative_slope: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    let (fan_in, _) = compute_fan_in_fan_out(dims);
    let gain = (2.0f32 / (1.0 + negative_slope * negative_slope)).sqrt();
    let bound = gain * (3.0f32 / fan_in as f32).sqrt();
    let data: Vec<f32> = (0..numel_of(dims))
        .map(|_| (rng.next_f32_open() * 2.0 - 1.0) * bound)
        .collect();
    DenseTensor::from_f32_slice(ctx, dims, &data)
}

pub fn kaiming_normal(
    ctx: &ComputeContext,
    dims: &[i64],
    negative_slope: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    let (fan_in, _) = compute_fan_in_fan_out(dims);
    let gain = (2.0f32 / (1.0 + negative_slope * negative_slope)).sqrt();
    let std = gain / (fan_in as f32).sqrt();
    let data = rng.normal_vec(numel_of(dims), std);
    DenseTensor::from_f32_slice(ctx, dims, &data)
}

/// Truncated normal initialization (`torch.nn.init.trunc_normal_`, rejection sampling within `[a, b]`).
pub fn trunc_normal(
    ctx: &ComputeContext,
    dims: &[i64],
    mean: f32,
    std: f32,
    a: f32,
    b: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    if a >= b {
        return Err(ComputeError::InvalidArgument("trunc_normal requires a < b"));
    }
    let n = numel_of(dims);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let batch = rng.normal_vec(64, std);
        for v in batch {
            let x = mean + v;
            if x >= a && x <= b {
                out.push(x);
                if out.len() == n {
                    break;
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, dims, &out)
}

/// Exact orthogonal matrix initialization (`torch.nn.init.orthogonal_`) via Modified Gram-Schmidt QR.
/// Guarantees `W @ W^T = gain^2 * I` (for `rows <= cols`) or `W^T @ W = gain^2 * I` (`rows >= cols`).
pub fn orthogonal(
    ctx: &ComputeContext,
    dims: &[i64],
    gain: f32,
    rng: &mut SplitMix64,
) -> ComputeResult<DenseTensor> {
    if dims.len() < 2 {
        return Err(ComputeError::InvalidArgument("orthogonal init requires rank >= 2"));
    }
    let rows = dims[0] as usize;
    let cols: usize = dims[1..].iter().map(|&d| d as usize).product();
    let transposed = rows < cols;
    let (m, n) = if transposed { (cols, rows) } else { (rows, cols) };

    // Generate Gaussian matrix A[m, n] and run Modified Gram-Schmidt on its `n` columns.
    let raw = rng.normal_vec(m * n, 1.0);
    let mut q = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            q[r * n + c] = raw[r * n + c] as f64;
        }
    }
    for j in 0..n {
        for i in 0..j {
            let mut dot = 0.0f64;
            for r in 0..m {
                dot += q[r * n + i] * q[r * n + j];
            }
            for r in 0..m {
                q[r * n + j] -= dot * q[r * n + i];
            }
        }
        let mut norm = 0.0f64;
        for r in 0..m {
            norm += q[r * n + j] * q[r * n + j];
        }
        norm = norm.sqrt().max(1e-12);
        for r in 0..m {
            q[r * n + j] /= norm;
        }
    }

    let mut out = vec![0.0f32; rows * cols];
    if !transposed {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (q[r * cols + c] * gain as f64) as f32;
            }
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = (q[c * rows + r] * gain as f64) as f32;
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, dims, &out)
}
