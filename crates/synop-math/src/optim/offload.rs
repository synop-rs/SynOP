//! DeepSpeed ZeRO-Offload style Asynchronous Gradient Offloader (`AsyncGradOffloader`):
//! - Dedicated low-priority D2H copy stream overlapped with compute backward
//! - 2-slot Ping-Pong host staging buffers protected by `DenseTensor::record_stream`
//!   (event-gated deferred allocator reuse prevents premature VRAM overwrite!)
//! - Host-resident FP32 gradient accumulation + Host AdamW optimizer states (0 optimizer VRAM!)

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{CopyEndpoint, EventFlags, ExecutionStream, StreamLeaseKind, StreamPriority};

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

/// Telemetry returned by [`AsyncGradOffloader::step_host_adamw`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OffloadStepStats {
    pub step: u64,
    pub micro_batches_accumulated: usize,
    pub offloaded_grad_bytes: usize,
    pub host_optimizer_state_bytes: usize,
    pub deferred_recycles_promoted: usize,
}

struct StagingSlot {
    bytes: Vec<u8>,
    in_flight_param: Option<usize>,
    in_flight_numel: usize,
}

impl StagingSlot {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            in_flight_param: None,
            in_flight_numel: 0,
        }
    }
}

/// Asynchronous Gradient Offloader & Host-RAM AdamW engine (100% `#![forbid(unsafe_code)]`).
///
/// Overlaps D2H gradient streaming on a dedicated HAL stream with GPU backward computation while
/// holding FP32 gradient accumulators and AdamW moments `(m, v)` permanently in host RAM.
pub struct AsyncGradOffloader {
    ctx: Arc<ComputeContext>,
    d2h_stream: Arc<dyn ExecutionStream>,
    param_shapes: Vec<Vec<i64>>,
    host_grads: Vec<Vec<f32>>,
    host_m: Vec<Vec<f32>>,
    host_v: Vec<Vec<f32>>,
    /// 2-slot Ping-Pong staging buffers for overlapped async D2H DMA.
    slots: [StagingSlot; 2],
    next_slot: usize,
    step: u64,
    micro_batches: usize,
    offloaded_bytes_this_step: usize,
    cfg: OffloadAdamWConfig,
}

impl AsyncGradOffloader {
    /// Creates an async gradient offloader bound to `ctx` (CPU or CUDA) for `params`.
    pub fn new(
        ctx: Arc<ComputeContext>,
        params: &[&DenseTensor],
        cfg: OffloadAdamWConfig,
    ) -> ComputeResult<Self> {
        let d2h_stream = ctx.device().create_stream(
            StreamPriority::Low,
            StreamLeaseKind::Dedicated,
            None,
        )?;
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
            host_v.push(vec![0.0f32; n]);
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
            cfg,
        })
    }

    pub fn host_optimizer_state_bytes(&self) -> usize {
        // Host holds grad accumulator + m + v (3 * FP32 per param) -> 0 bytes on GPU VRAM!
        self.host_grads.iter().map(|g| g.len() * 12).sum()
    }

    pub fn num_params(&self) -> usize {
        self.host_grads.len()
    }

    /// Drains a specific Ping/Pong slot after ensuring `d2h_stream` has completed its DMA,
    /// accumulating its FP32 payload into `host_grads[param_idx]`.
    fn drain_slot(&mut self, slot_idx: usize) -> ComputeResult<()> {
        if self.slots[slot_idx].in_flight_param.is_none() {
            return Ok(());
        }
        self.ctx.device().synchronize(self.d2h_stream.as_ref())?;
        let param_idx = self.slots[slot_idx].in_flight_param.take().unwrap();
        let numel = self.slots[slot_idx].in_flight_numel;
        let bytes = &self.slots[slot_idx].bytes[..numel * 4];
        let acc = &mut self.host_grads[param_idx];
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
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

    /// Enqueues an asynchronous D2H offload of `grad` for parameter `param_idx`.
    ///
    /// Takes ownership of `grad` (or a cheap `Arc` clone), marks `grad.record_stream(d2h_stream)`
    /// so `CachingAllocator` defers VRAM reuse until DMA completes, issues `copy_async` on the
    /// dedicated `d2h_stream`, and immediately drops `grad` to release VRAM as soon as DMA finishes.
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

        // GPU async path:
        // 1. Fence compute stream -> d2h_stream (no host stall!)
        let ready_ev = self
            .ctx
            .device()
            .record_event(self.ctx.stream().as_ref(), EventFlags::DEFAULT)?;
        self.ctx
            .device()
            .wait_event(self.d2h_stream.as_ref(), &ready_ev)?;

        // 2. Drain the chosen Ping/Pong slot before reusing its host staging buffer.
        let slot_idx = self.next_slot;
        self.next_slot ^= 1;
        self.drain_slot(slot_idx)?;

        if self.slots[slot_idx].bytes.len() < byte_len {
            self.slots[slot_idx].bytes.resize(byte_len, 0u8);
        }

        // 3. Issue non-blocking D2H DMA on dedicated d2h_stream and record stream on `grad`
        //    so `CachingAllocator` will NOT overwrite `grad`'s VRAM before DMA completes!
        self.ctx.device().copy_async(
            self.d2h_stream.as_ref(),
            CopyEndpoint::device_buf(grad.buffer(), 0),
            CopyEndpoint::host_slice_mut(&mut self.slots[slot_idx].bytes[..byte_len], false),
            byte_len,
        )?;
        grad.record_stream(self.d2h_stream.as_ref())?;
        self.slots[slot_idx].in_flight_param = Some(param_idx);
        self.slots[slot_idx].in_flight_numel = numel;

        // Dropping `grad` here places it into `CachingAllocator::pending_free` until DMA finishes!
        drop(grad);
        Ok(())
    }

    /// Marks completion of one micro-batch of gradient offloading.
    pub fn finish_micro_batch(&mut self) {
        self.micro_batches += 1;
    }

    /// Synchronizes all in-flight D2H transfers and accumulates them into host RAM.
    pub fn flush(&mut self) -> ComputeResult<usize> {
        self.drain_slot(0)?;
        self.drain_slot(1)?;
        Ok(self.ctx.allocator().poll_deferred())
    }

    /// Executes host-RAM AdamW over accumulated gradients (averaged by `micro_batches.max(1)`),
    /// uploads updated weights back to `params_on_device`, and clears host gradient accumulators.
    pub fn step_host_adamw(
        &mut self,
        params_on_device: &mut [&mut DenseTensor],
    ) -> ComputeResult<OffloadStepStats> {
        if params_on_device.len() != self.host_grads.len() {
            return Err(ComputeError::InvalidArgument(
                "AsyncGradOffloader::step_host_adamw: param count mismatch",
            ));
        }
        let promoted = self.flush()?;
        let mb = self.micro_batches.max(1);
        let inv_mb = 1.0f32 / (mb as f32);

        // Validate finiteness across all accumulated host grads BEFORE mutating any weight.
        for g in &self.host_grads {
            synop_dtype::validate_slice_f32(g).map_err(|_| {
                ComputeError::InvalidArgument(
                    "AsyncGradOffloader::step_host_adamw: non-finite gradient rejected",
                )
            })?;
        }

        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - self.cfg.beta1.powi(t);
        let bc2 = 1.0 - self.cfg.beta2.powi(t);
        let lr = self.cfg.lr;
        let wd = self.cfg.weight_decay;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let eps = self.cfg.eps;

        for (idx, param) in params_on_device.iter_mut().enumerate() {
            let mut w_host = param.to_f32_vec(&self.ctx)?;
            let g_acc = &mut self.host_grads[idx];
            let m = &mut self.host_m[idx];
            let v = &mut self.host_v[idx];

            for i in 0..w_host.len() {
                let g = g_acc[i] * inv_mb;
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                // Decoupled AdamW weight decay
                w_host[i] = w_host[i] * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps);
                g_acc[i] = 0.0;
            }

            let updated = DenseTensor::from_f32_slice(&self.ctx, &self.param_shapes[idx], &w_host)?;
            **param = updated;
        }

        let stats = OffloadStepStats {
            step: self.step,
            micro_batches_accumulated: mb,
            offloaded_grad_bytes: self.offloaded_bytes_this_step,
            host_optimizer_state_bytes: self.host_optimizer_state_bytes(),
            deferred_recycles_promoted: promoted,
        };
        self.micro_batches = 0;
        self.offloaded_bytes_this_step = 0;
        Ok(stats)
    }
}
