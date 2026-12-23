//! DeepSpeed ZeRO-Offload style Asynchronous Gradient Offloader (`AsyncGradOffloader`):
//! - Dedicated low-priority D2H copy stream overlapped with compute backward
//! - 2-slot Ping-Pong **page-locked (`cuMemHostAlloc`)** staging buffers protected by
//!   `DenseTensor::record_stream` (event-gated deferred allocator reuse)
//! - Host-RAM execution for **ALL 7 major optimizers**:
//!   `Sgd`, `Adam`, `AdamW`, `Lion` (33% less host RAM!), `Rmsprop`, `Adagrad`, and `Muon`
//!   (Newton-Schulz orthogonalized momentum) — **0 bytes of optimizer state in GPU VRAM!**

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{
    AllocHint, CopyEndpoint, DeviceBuffer, EventFlags, ExecutionStream, StreamLeaseKind,
    StreamPriority,
};

/// Configuration for host-side AdamW inside [`AsyncGradOffloader`].
#[derive(Clone, Copy, Debug)]
pub struct OffloadAdamWConfig {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for OffloadAdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-2,
        }
    }
}

/// Host-side optimizer family supported by [`AsyncGradOffloader`] (0 bytes of optimizer VRAM!).
#[derive(Clone, Copy, Debug)]
pub enum OffloadOptimizerKind {
    Sgd {
        lr: f32,
        momentum: f32,
        weight_decay: f32,
    },
    Adam {
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    },
    AdamW {
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    },
    /// Sign-momentum Lion optimizer: stores ONLY 1 moment (`m`) -> 33% less host RAM than AdamW!
    Lion {
        lr: f32,
        beta1: f32,
        beta2: f32,
        weight_decay: f32,
    },
    Rmsprop {
        lr: f32,
        alpha: f32,
        eps: f32,
        momentum: f32,
        weight_decay: f32,
    },
    Adagrad {
        lr: f32,
        eps: f32,
        weight_decay: f32,
    },
    /// Newton-Schulz orthogonalized momentum (`Muon`) for 2D weight matrices (falls back to
    /// momentum SGD for 1D bias/norm vectors).
    Muon {
        lr: f32,
        momentum: f32,
        weight_decay: f32,
        ns_steps: usize,
    },
}

impl From<OffloadAdamWConfig> for OffloadOptimizerKind {
    fn from(c: OffloadAdamWConfig) -> Self {
        Self::AdamW {
            lr: c.lr,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            weight_decay: c.weight_decay,
        }
    }
}

impl OffloadOptimizerKind {
    fn needs_second_moment(&self) -> bool {
        matches!(
            self,
            Self::Adam { .. } | Self::AdamW { .. } | Self::Rmsprop { .. }
        )
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Sgd { .. } => "sgd",
            Self::Adam { .. } => "adam",
            Self::AdamW { .. } => "adamw",
            Self::Lion { .. } => "lion",
            Self::Rmsprop { .. } => "rmsprop",
            Self::Adagrad { .. } => "adagrad",
            Self::Muon { .. } => "muon",
        }
    }
}

/// Telemetry returned by [`AsyncGradOffloader::step_host`] / [`AsyncGradOffloader::step_host_adamw`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OffloadStepStats {
    pub step: u64,
    pub micro_batches_accumulated: usize,
    pub offloaded_grad_bytes: usize,
    pub host_optimizer_state_bytes: usize,
    pub pinned_staging_bytes: usize,
    pub deferred_recycles_promoted: usize,
}

struct StagingSlot {
    /// Page-locked (`cuMemHostAlloc`) buffer on CUDA, or standard host buffer on CPU.
    pinned_buf: Option<Box<dyn DeviceBuffer>>,
    capacity_bytes: usize,
    in_flight_param: Option<usize>,
    in_flight_numel: usize,
}

impl StagingSlot {
    fn new() -> Self {
        Self {
            pinned_buf: None,
            capacity_bytes: 0,
            in_flight_param: None,
            in_flight_numel: 0,
        }
    }

    fn ensure_capacity(
        &mut self,
        ctx: &ComputeContext,
        required_bytes: usize,
    ) -> ComputeResult<()> {
        if self.capacity_bytes >= required_bytes && self.pinned_buf.is_some() {
            return Ok(());
        }
        let alloc_bytes = required_bytes.max(256).next_power_of_two();
        let buf = ctx
            .device()
            .allocate(alloc_bytes, 256, AllocHint::host_pinned())?;
        self.capacity_bytes = alloc_bytes;
        self.pinned_buf = Some(buf);
        Ok(())
    }
}

/// Asynchronous Gradient Offloader & Multi-Optimizer Host-RAM engine (`#![forbid(unsafe_code)]`).
///
/// Overlaps page-locked (`cuMemHostAlloc`) D2H gradient streaming on a dedicated HAL stream with
/// GPU backward computation while keeping all gradient accumulators and optimizer states in host RAM.
pub struct AsyncGradOffloader {
    ctx: Arc<ComputeContext>,
    d2h_stream: Arc<dyn ExecutionStream>,
    param_shapes: Vec<Vec<i64>>,
    host_grads: Vec<Vec<f32>>,
    host_m: Vec<Vec<f32>>,
    host_v: Vec<Vec<f32>>,
    /// 2-slot Ping-Pong page-locked staging buffers for overlapped async D2H DMA.
    slots: [StagingSlot; 2],
    next_slot: usize,
    step: u64,
    micro_batches: usize,
    offloaded_bytes_this_step: usize,
    kind: OffloadOptimizerKind,
}

impl AsyncGradOffloader {
    /// Creates an AdamW async gradient offloader bound to `ctx` (CPU or CUDA) for `params`.
    pub fn new(
        ctx: Arc<ComputeContext>,
        params: &[&DenseTensor],
        cfg: OffloadAdamWConfig,
    ) -> ComputeResult<Self> {
        Self::with_optimizer(ctx, params, OffloadOptimizerKind::from(cfg))
    }

    /// Creates an async gradient offloader using ANY of the 7 [`OffloadOptimizerKind`] optimizers
    /// (`Sgd`, `Adam`, `AdamW`, `Lion`, `Rmsprop`, `Adagrad`, `Muon`).
    pub fn with_optimizer(
        ctx: Arc<ComputeContext>,
        params: &[&DenseTensor],
        kind: OffloadOptimizerKind,
    ) -> ComputeResult<Self> {
        let d2h_stream = ctx.device().create_stream(
            StreamPriority::Low,
            StreamLeaseKind::Dedicated,
            None,
        )?;
        let need_v = kind.needs_second_moment();
        let mut param_shapes = Vec::with_capacity(params.len());
        let mut host_grads = Vec::with_capacity(params.len());
        let mut host_m = Vec::with_capacity(params.len());
        let mut host_v = Vec::with_capacity(params.len());

        for p in params {
            if p.dtype() != ScalarDType::F32 {
                return Err(ComputeError::InvalidArgument(
                    "AsyncGradOffloader currently requires F32 parameters",
                ));
            }
            let n = p.numel();
            let shape: Vec<i64> = (0..p.rank()).map(|i| p.dims()[i] as i64).collect();
            param_shapes.push(shape);
            host_grads.push(vec![0.0f32; n]);
            host_m.push(vec![0.0f32; n]);
            host_v.push(if need_v { vec![0.0f32; n] } else { Vec::new() });
        }

        Ok(Self {
            ctx,
            d2h_stream,
            param_shapes,
            host_grads,
            host_m,
            host_v,
            slots: [StagingSlot::new(), StagingSlot::new()],
            next_slot: 0,
            step: 0,
            micro_batches: 0,
            offloaded_bytes_this_step: 0,
            kind,
        })
    }

    pub fn optimizer_kind(&self) -> OffloadOptimizerKind {
        self.kind
    }

    pub fn host_optimizer_state_bytes(&self) -> usize {
        let g_b: usize = self.host_grads.iter().map(|g| g.len() * 4).sum();
        let m_b: usize = self.host_m.iter().map(|m| m.len() * 4).sum();
        let v_b: usize = self.host_v.iter().map(|v| v.len() * 4).sum();
        g_b + m_b + v_b
    }

    pub fn pinned_staging_bytes(&self) -> usize {
        self.slots[0].capacity_bytes + self.slots[1].capacity_bytes
    }

    pub fn num_params(&self) -> usize {
        self.host_grads.len()
    }

    fn drain_slot(&mut self, slot_idx: usize) -> ComputeResult<()> {
        if self.slots[slot_idx].in_flight_param.is_none() {
            return Ok(());
        }
        self.ctx.device().synchronize(self.d2h_stream.as_ref())?;
        let param_idx = self.slots[slot_idx].in_flight_param.take().unwrap();
        let numel = self.slots[slot_idx].in_flight_numel;
        let buf = self.slots[slot_idx]
            .pinned_buf
            .as_ref()
            .ok_or(ComputeError::InvalidArgument("missing pinned staging buffer"))?;
        let bytes = buf
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument(
                "pinned staging buffer is not host-readable",
            ))?;
        let acc = &mut self.host_grads[param_idx];
        for (i, chunk) in bytes[..numel * 4].chunks_exact(4).enumerate() {
            let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(ComputeError::InvalidArgument(
                    "AsyncGradOffloader: non-finite (NaN/Inf) offloaded gradient rejected",
                ));
            }
            acc[i] += v;
        }
        Ok(())
    }

    /// Enqueues an asynchronous page-locked D2H offload of `grad` for parameter `param_idx`.
    pub fn enqueue_grad(&mut self, param_idx: usize, grad: DenseTensor) -> ComputeResult<()> {
        if param_idx >= self.host_grads.len() {
            return Err(ComputeError::InvalidArgument(
                "AsyncGradOffloader::enqueue_grad: param_idx out of bounds",
            ));
        }
        if grad.dtype() != ScalarDType::F32 || grad.numel() != self.host_grads[param_idx].len() {
            return Err(ComputeError::InvalidArgument(
                "AsyncGradOffloader::enqueue_grad: dtype or numel mismatch",
            ));
        }
        let numel = grad.numel();
        let byte_len = numel * 4;
        self.offloaded_bytes_this_step += byte_len;

        // CPU fast-path: accumulate directly with zero extra copy.
        if self.ctx.device_kind() == synop_hal::DeviceKind::CPU {
            let src = grad.as_host_f32()?;
            synop_dtype::validate_slice_f32(src).map_err(|_| {
                ComputeError::InvalidArgument(
                    "AsyncGradOffloader: non-finite (NaN/Inf) gradient rejected",
                )
            })?;
            let acc = &mut self.host_grads[param_idx];
            for (d, &s) in acc.iter_mut().zip(src.iter()) {
                *d += s;
            }
            return Ok(());
        }

        // GPU async path with real cuMemHostAlloc page-locked staging:
        let ready_ev = self
            .ctx
            .device()
            .record_event(self.ctx.stream().as_ref(), EventFlags::DEFAULT)?;
        self.ctx
            .device()
            .wait_event(self.d2h_stream.as_ref(), &ready_ev)?;

        let slot_idx = self.next_slot;
        self.next_slot ^= 1;
        self.drain_slot(slot_idx)?;
        self.slots[slot_idx].ensure_capacity(&self.ctx, byte_len)?;

        let dst_slice = self.slots[slot_idx]
            .pinned_buf
            .as_mut()
            .unwrap()
            .as_host_slice_mut()
            .ok_or(ComputeError::InvalidArgument(
                "pinned staging buffer is not host-writable",
            ))?;

        self.ctx.device().copy_async(
            self.d2h_stream.as_ref(),
            CopyEndpoint::device_buf(grad.buffer(), 0),
            CopyEndpoint::host_slice_mut(&mut dst_slice[..byte_len], true),
            byte_len,
        )?;
        grad.record_stream(self.d2h_stream.as_ref())?;
        self.slots[slot_idx].in_flight_param = Some(param_idx);
        self.slots[slot_idx].in_flight_numel = numel;

        drop(grad);
        Ok(())
    }

    pub fn finish_micro_batch(&mut self) {
        self.micro_batches += 1;
    }

    pub fn flush(&mut self) -> ComputeResult<usize> {
        self.drain_slot(0)?;
        self.drain_slot(1)?;
        Ok(self.ctx.allocator().poll_deferred())
    }

    /// Alias for [`Self::step_host`] retained for backwards compatibility.
    pub fn step_host_adamw(
        &mut self,
        params_on_device: &mut [&mut DenseTensor],
    ) -> ComputeResult<OffloadStepStats> {
        self.step_host(params_on_device)
    }

    /// Executes the configured host-RAM optimizer (`Sgd`/`Adam`/`AdamW`/`Lion`/`Rmsprop`/`Adagrad`/`Muon`)
    /// over accumulated gradients, uploads updated weights back to `params_on_device`, and zeros host grads.
    pub fn step_host(
        &mut self,
        params_on_device: &mut [&mut DenseTensor],
    ) -> ComputeResult<OffloadStepStats> {
        if params_on_device.len() != self.host_grads.len() {
            return Err(ComputeError::InvalidArgument(
                "AsyncGradOffloader::step_host: param count mismatch",
            ));
        }
        let promoted = self.flush()?;
        let mb = self.micro_batches.max(1);
        let inv_mb = 1.0f32 / (mb as f32);

        for g in &self.host_grads {
            synop_dtype::validate_slice_f32(g).map_err(|_| {
                ComputeError::InvalidArgument(
                    "AsyncGradOffloader::step_host: non-finite gradient rejected",
                )
            })?;
        }

        self.step += 1;
        let t = self.step as i32;
        let kind = self.kind;

        for (idx, param) in params_on_device.iter_mut().enumerate() {
            let mut w_host = param.to_f32_vec(&self.ctx)?;
            let g_acc = &mut self.host_grads[idx];
            let m = &mut self.host_m[idx];
            let v = &mut self.host_v[idx];

            match kind {
                OffloadOptimizerKind::Sgd {
                    lr,
                    momentum,
                    weight_decay,
                } => {
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb + weight_decay * w_host[i];
                        let vel = if momentum != 0.0 {
                            m[i] = momentum * m[i] + g;
                            m[i]
                        } else {
                            g
                        };
                        w_host[i] -= lr * vel;
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::Adam {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                } => {
                    let bc1 = 1.0 - beta1.powi(t);
                    let bc2 = 1.0 - beta2.powi(t);
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb + weight_decay * w_host[i];
                        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                        w_host[i] -= lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::AdamW {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                } => {
                    let bc1 = 1.0 - beta1.powi(t);
                    let bc2 = 1.0 - beta2.powi(t);
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb;
                        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                        w_host[i] = w_host[i] * (1.0 - lr * weight_decay)
                            - lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + eps);
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::Lion {
                    lr,
                    beta1,
                    beta2,
                    weight_decay,
                } => {
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb;
                        let interp = beta1 * m[i] + (1.0 - beta1) * g;
                        let sign = if interp > 0.0 {
                            1.0
                        } else if interp < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        w_host[i] = w_host[i] * (1.0 - lr * weight_decay) - lr * sign;
                        m[i] = beta2 * m[i] + (1.0 - beta2) * g;
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::Rmsprop {
                    lr,
                    alpha,
                    eps,
                    momentum,
                    weight_decay,
                } => {
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb + weight_decay * w_host[i];
                        v[i] = alpha * v[i] + (1.0 - alpha) * g * g;
                        let denom = v[i].sqrt() + eps;
                        if momentum > 0.0 {
                            m[i] = momentum * m[i] + g / denom;
                            w_host[i] -= lr * m[i];
                        } else {
                            w_host[i] -= lr * g / denom;
                        }
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::Adagrad {
                    lr,
                    eps,
                    weight_decay,
                } => {
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb + weight_decay * w_host[i];
                        m[i] += g * g;
                        w_host[i] -= lr * g / (m[i].sqrt() + eps);
                        g_acc[i] = 0.0;
                    }
                }
                OffloadOptimizerKind::Muon {
                    lr,
                    momentum,
                    weight_decay,
                    ns_steps,
                } => {
                    let mut upd = vec![0.0f32; w_host.len()];
                    for i in 0..w_host.len() {
                        let g = g_acc[i] * inv_mb;
                        m[i] = momentum * m[i] + g;
                        upd[i] = m[i];
                        g_acc[i] = 0.0;
                    }
                    if self.param_shapes[idx].len() == 2 {
                        let rows = self.param_shapes[idx][0] as usize;
                        let cols = self.param_shapes[idx][1] as usize;
                        host_newton_schulz_orthogonalize(&mut upd, rows, cols, ns_steps.max(1));
                    }
                    for i in 0..w_host.len() {
                        w_host[i] = w_host[i] * (1.0 - lr * weight_decay) - lr * upd[i];
                    }
                }
            }

            let updated = DenseTensor::from_f32_slice(&self.ctx, &self.param_shapes[idx], &w_host)?;
            **param = updated;
        }

        let stats = OffloadStepStats {
            step: self.step,
            micro_batches_accumulated: mb,
            offloaded_grad_bytes: self.offloaded_bytes_this_step,
            host_optimizer_state_bytes: self.host_optimizer_state_bytes(),
            pinned_staging_bytes: self.pinned_staging_bytes(),
            deferred_recycles_promoted: promoted,
        };
        self.micro_batches = 0;
        self.offloaded_bytes_this_step = 0;
        Ok(stats)
    }
}

/// Host-side quintic Newton-Schulz matrix orthogonalization (`X <- aX + b(XX^T)X + c(XX^T)^2 X`)
/// matching `muon_newton_schulz_5` coefficients (`a=3.4445, b=-4.7750, c=2.0315`).
fn host_newton_schulz_orthogonalize(x: &mut [f32], rows: usize, cols: usize, steps: usize) {
    let norm = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if norm < 1e-7 {
        return;
    }
    let inv = (1.0 / norm) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
    let (a, b, c) = (3.4445f32, -4.7750f32, 2.0315f32);
    let mut gram = vec![0.0f32; rows * rows];
    let mut gram2 = vec![0.0f32; rows * rows];
    let mut next = vec![0.0f32; rows * cols];

    for _ in 0..steps {
        // gram = X @ X^T [rows, rows]
        for i in 0..rows {
            for j in 0..rows {
                let mut s = 0.0f32;
                for k in 0..cols {
                    s += x[i * cols + k] * x[j * cols + k];
                }
                gram[i * rows + j] = s;
            }
        }
        // gram2 = gram @ gram
        for i in 0..rows {
            for j in 0..rows {
                let mut s = 0.0f32;
                for k in 0..rows {
                    s += gram[i * rows + k] * gram[k * rows + j];
                }
                gram2[i * rows + j] = s;
            }
        }
        // next = a*X + (b*gram + c*gram2) @ X
        for i in 0..rows {
            for j in 0..cols {
                let mut s = a * x[i * cols + j];
                for k in 0..rows {
                    s += (b * gram[i * rows + k] + c * gram2[i * rows + k]) * x[k * cols + j];
                }
                next[i * cols + j] = s;
            }
        }
        x.copy_from_slice(&next);
    }
}
