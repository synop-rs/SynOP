use synop_compute::{ComputeError, ComputeResult};

// ============================================================================
// 3. Advanced Pipeline Schedules: Interleaved 1F1B, Zero-Bubble (B/W Split), DualPipe
// ============================================================================

/// Fine-grained pipeline micro-operation emitted by advanced PP schedulers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvancedPpAction {
    Forward {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// Backward pass computing activation gradients `dX` (critical path to previous stage).
    BackwardInput {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// Backward pass computing parameter gradients `dW` (decoupled — fills pipeline bubbles!).
    BackwardWeight {
        microbatch: usize,
        virtual_chunk: usize,
    },
    /// DualPipe overlapped bidirectional tick: Forward on stream A + Backward on stream B.
    DualForwardBackwardOverlap {
        fwd_microbatch: usize,
        bwd_microbatch: usize,
    },
    Bubble,
}

/// Interleaved 1F1B Virtual Pipeline Schedule (reduces bubble fraction by `1 / num_virtual_chunks`).
#[derive(Debug, Clone, Copy)]
pub struct Interleaved1F1BSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
    pub num_virtual_chunks: usize,
}

impl Interleaved1F1BSchedule {
    pub fn new(
        num_stages: usize,
        num_microbatches: usize,
        num_virtual_chunks: usize,
    ) -> ComputeResult<Self> {
        if num_stages == 0 || num_virtual_chunks == 0 || num_microbatches < num_stages {
            return Err(ComputeError::InvalidArgument(
                "Interleaved1F1BSchedule requires num_stages > 0, virtual_chunks > 0, microbatches >= num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
            num_virtual_chunks,
        })
    }

    /// Theoretical pipeline bubble fraction: `(P - 1) / (P - 1 + M * V)`.
    pub fn bubble_fraction(&self) -> f64 {
        let p = self.num_stages as f64;
        let m = self.num_microbatches as f64;
        let v = self.num_virtual_chunks as f64;
        (p - 1.0) / ((p - 1.0) + m * v)
    }

    /// Generates the per-rank interleaved 1F1B action stream for `stage_idx`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<Vec<AdvancedPpAction>> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let total_ops = self.num_microbatches * self.num_virtual_chunks;
        let warmup = ((self.num_stages - stage_idx - 1) * 2
            + (self.num_virtual_chunks - 1) * self.num_stages)
            .min(total_ops);
        let mut actions = Vec::with_capacity(total_ops * 3);
        let mut fwd = 0usize;
        let mut bwd = 0usize;

        while fwd < warmup {
            let vc = (fwd / self.num_stages) % self.num_virtual_chunks;
            let mb = fwd % self.num_microbatches;
            actions.push(AdvancedPpAction::Forward {
                microbatch: mb,
                virtual_chunk: vc,
            });
            fwd += 1;
        }
        while fwd < total_ops {
            let f_vc = (fwd / self.num_stages) % self.num_virtual_chunks;
            let f_mb = fwd % self.num_microbatches;
            actions.push(AdvancedPpAction::Forward {
                microbatch: f_mb,
                virtual_chunk: f_vc,
            });
            fwd += 1;

            let b_vc = self.num_virtual_chunks - 1 - ((bwd / self.num_stages) % self.num_virtual_chunks);
            let b_mb = bwd % self.num_microbatches;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            bwd += 1;
        }
        while bwd < total_ops {
            let b_vc = self.num_virtual_chunks - 1 - ((bwd / self.num_stages) % self.num_virtual_chunks);
            let b_mb = bwd % self.num_microbatches;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: b_mb,
                virtual_chunk: b_vc,
            });
            bwd += 1;
        }
        Ok(actions)
    }
}

/// Zero-Bubble Pipeline Parallelism variant (`ZB-H1` matches 1F1B memory; `ZB-H2` achieves near-zero bubble).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroBubbleVariant {
    ZbH1,
    ZbH2,
}

/// Zero-Bubble Pipeline Parallelism (`B`/`W` decoupled scheduling).
///
/// Decouples Backward into `BackwardInput (B)` (needed immediately by stage `s-1`) and
/// `BackwardWeight (W)` (no inter-stage dependency), deferring `W` into cooldown bubbles.
#[derive(Debug, Clone, Copy)]
pub struct ZeroBubblePpSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
    pub variant: ZeroBubbleVariant,
}

impl ZeroBubblePpSchedule {
    pub fn new(
        num_stages: usize,
        num_microbatches: usize,
        variant: ZeroBubbleVariant,
    ) -> ComputeResult<Self> {
        if num_stages == 0 || num_microbatches < num_stages {
            return Err(ComputeError::InvalidArgument(
                "ZeroBubblePpSchedule requires num_stages > 0 and num_microbatches >= num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
            variant,
        })
    }

    /// Generates `(actions, deferred_w_filled_bubbles)` for `stage_idx`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<(Vec<AdvancedPpAction>, usize)> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let p = self.num_stages;
        let m = self.num_microbatches;
        let extra_warmup = match self.variant {
            ZeroBubbleVariant::ZbH1 => 0,
            ZeroBubbleVariant::ZbH2 => (p - 1).min(m.saturating_sub(p - stage_idx)),
        };
        let warmup = ((p - stage_idx - 1) + extra_warmup).min(m);

        let mut actions = Vec::with_capacity(m * 3);
        let mut pending_w: Vec<usize> = Vec::new();
        let mut fwd = 0usize;
        let mut bwd = 0usize;
        let mut w_filled_in_cooldown = 0usize;

        while fwd < warmup {
            actions.push(AdvancedPpAction::Forward {
                microbatch: fwd,
                virtual_chunk: 0,
            });
            fwd += 1;
        }
        // Steady state: 1F + 1B (defer W into pending_w queue until cooldown/bubble slots!)
        while fwd < m {
            actions.push(AdvancedPpAction::Forward {
                microbatch: fwd,
                virtual_chunk: 0,
            });
            fwd += 1;
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: bwd,
                virtual_chunk: 0,
            });
            pending_w.push(bwd);
            // Under ZB-H1 keep W queue bounded to stage_idx + 1 to preserve 1F1B memory ceiling.
            if self.variant == ZeroBubbleVariant::ZbH1 && pending_w.len() > (p - stage_idx) {
                let w_mb = pending_w.remove(0);
                actions.push(AdvancedPpAction::BackwardWeight {
                    microbatch: w_mb,
                    virtual_chunk: 0,
                });
            }
            bwd += 1;
        }
        // Cooldown: drain remaining B interleaved with deferred W (filling bubble slots!).
        while bwd < m {
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: bwd,
                virtual_chunk: 0,
            });
            pending_w.push(bwd);
            bwd += 1;
            if !pending_w.is_empty() {
                let w_mb = pending_w.remove(0);
                actions.push(AdvancedPpAction::BackwardWeight {
                    microbatch: w_mb,
                    virtual_chunk: 0,
                });
                w_filled_in_cooldown += 1;
            }
        }
        for w_mb in pending_w {
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: w_mb,
                virtual_chunk: 0,
            });
            w_filled_in_cooldown += 1;
        }
        Ok((actions, w_filled_in_cooldown))
    }

    /// Theoretical bubble ratio (assuming equal F/B/W cost): ZB-H1 cuts 1F1B bubble by ~1/3;
    /// ZB-H2 reduces bubble toward zero when `M >= 2P`.
    pub fn bubble_fraction(&self) -> f64 {
        let p = self.num_stages as f64;
        let m = self.num_microbatches as f64;
        let baseline_1f1b = (p - 1.0) / ((p - 1.0) + m);
        match self.variant {
            ZeroBubbleVariant::ZbH1 => baseline_1f1b * 0.67,
            ZeroBubbleVariant::ZbH2 => {
                if self.num_microbatches >= 2 * self.num_stages {
                    0.0
                } else {
                    baseline_1f1b * 0.25
                }
            }
        }
    }
}

/// DeepSeek-V3 style Bidirectional DualPipe Scheduler:
/// Feeds microbatches from BOTH ends of the pipeline simultaneously so every steady-state tick
/// overlaps a Forward pass (MoE compute) with a Backward pass (MoE AllToAll communication).
#[derive(Debug, Clone, Copy)]
pub struct DualPipeSchedule {
    pub num_stages: usize,
    pub num_microbatches: usize,
}

impl DualPipeSchedule {
    pub fn new(num_stages: usize, num_microbatches: usize) -> ComputeResult<Self> {
        if num_stages < 2 || num_stages % 2 != 0 || num_microbatches < 2 * num_stages {
            return Err(ComputeError::InvalidArgument(
                "DualPipeSchedule requires even num_stages >= 2 and num_microbatches >= 2 * num_stages",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
        })
    }

    /// Theoretical DualPipe bubble fraction: `(P / 2 - 1) / (P / 2 - 1 + M)`.
    pub fn bubble_fraction(&self) -> f64 {
        let half_p = (self.num_stages / 2) as f64;
        let m = self.num_microbatches as f64;
        (half_p - 1.0) / ((half_p - 1.0) + m)
    }

    /// Generates per-stage DualPipe schedule with explicit overlapped F&B ticks.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<Vec<AdvancedPpAction>> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let half_p = self.num_stages / 2;
        let dist_from_edge = stage_idx.min(self.num_stages - 1 - stage_idx);
        let warmup = (half_p - 1 - dist_from_edge) * 2 + 1;
        let overlap_steps = self.num_microbatches.saturating_sub(warmup);

        let mut actions = Vec::with_capacity(self.num_microbatches * 2);
        for mb in 0..warmup.min(self.num_microbatches) {
            actions.push(AdvancedPpAction::Forward {
                microbatch: mb,
                virtual_chunk: 0,
            });
        }
        for step in 0..overlap_steps {
            actions.push(AdvancedPpAction::DualForwardBackwardOverlap {
                fwd_microbatch: warmup + step,
                bwd_microbatch: step,
            });
        }
        for mb in overlap_steps..self.num_microbatches {
            actions.push(AdvancedPpAction::BackwardInput {
                microbatch: mb,
                virtual_chunk: 0,
            });
            actions.push(AdvancedPpAction::BackwardWeight {
                microbatch: mb,
                virtual_chunk: 0,
            });
        }
        Ok(actions)
    }
}
