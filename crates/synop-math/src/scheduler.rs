//! Complete PyTorch-compatible Learning Rate Scheduler Suite (`torch.optim.lr_scheduler`):
//! - `LrScheduler` trait
//! - `CosineWarmupScheduler`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `LinearLR`,
//!   `PolynomialLR`, `OneCycleLR`, `CosineAnnealingWarmRestarts`, and metric-driven `ReduceLROnPlateau`.

/// Common pure-functional step-indexed LR scheduler interface.
pub trait LrScheduler {
    fn lr_at(&self, step: usize) -> f32;
}

/// Linear warmup followed by cosine decay learning rate schedule.
#[derive(Clone, Copy, Debug)]
pub struct CosineWarmupScheduler {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineWarmupScheduler {
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step - self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (core::f32::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}

impl LrScheduler for CosineWarmupScheduler {
    fn lr_at(&self, step: usize) -> f32 {
        CosineWarmupScheduler::lr_at(self, step)
    }
}

/// Decays LR by `gamma` every `step_size` steps (`torch.optim.lr_scheduler.StepLR`).
#[derive(Clone, Copy, Debug)]
pub struct StepLR {
    pub base_lr: f32,
    pub step_size: usize,
    pub gamma: f32,
}

impl LrScheduler for StepLR {
    fn lr_at(&self, step: usize) -> f32 {
        let k = (step / self.step_size.max(1)) as i32;
        self.base_lr * self.gamma.powi(k)
    }
}

/// Decays LR by `gamma` at each milestone (`torch.optim.lr_scheduler.MultiStepLR`).
#[derive(Clone, Debug)]
pub struct MultiStepLR {
    pub base_lr: f32,
    pub milestones: Vec<usize>,
    pub gamma: f32,
}

impl LrScheduler for MultiStepLR {
    fn lr_at(&self, step: usize) -> f32 {
        let passed = self.milestones.iter().filter(|&&m| step >= m).count() as i32;
        self.base_lr * self.gamma.powi(passed)
    }
}

/// Exponential LR decay: `base_lr * gamma^step`.
#[derive(Clone, Copy, Debug)]
pub struct ExponentialLR {
    pub base_lr: f32,
    pub gamma: f32,
}

impl LrScheduler for ExponentialLR {
    fn lr_at(&self, step: usize) -> f32 {
        self.base_lr * self.gamma.powi(step as i32)
    }
}

/// Linear interpolation from `start_factor * base_lr` to `end_factor * base_lr` over `total_iters`.
#[derive(Clone, Copy, Debug)]
pub struct LinearLR {
    pub base_lr: f32,
    pub start_factor: f32,
    pub end_factor: f32,
    pub total_iters: usize,
}

impl LrScheduler for LinearLR {
    fn lr_at(&self, step: usize) -> f32 {
        let t = (step as f32 / self.total_iters.max(1) as f32).clamp(0.0, 1.0);
        self.base_lr * (self.start_factor + (self.end_factor - self.start_factor) * t)
    }
}

/// Polynomial LR decay: `(base_lr - end_lr) * (1 - step / total_iters)^power + end_lr`.
#[derive(Clone, Copy, Debug)]
pub struct PolynomialLR {
    pub base_lr: f32,
    pub end_lr: f32,
    pub total_iters: usize,
    pub power: f32,
}

impl LrScheduler for PolynomialLR {
    fn lr_at(&self, step: usize) -> f32 {
        if step >= self.total_iters {
            return self.end_lr;
        }
        let frac = 1.0 - (step as f32 / self.total_iters.max(1) as f32);
        self.end_lr + (self.base_lr - self.end_lr) * frac.powf(self.power)
    }
}

/// Super-convergence 1cycle policy (`torch.optim.lr_scheduler.OneCycleLR`, cosine annealing).
#[derive(Clone, Copy, Debug)]
pub struct OneCycleLR {
    pub max_lr: f32,
    pub total_steps: usize,
    pub pct_start: f32,
    pub div_factor: f32,
    pub final_div_factor: f32,
}

impl LrScheduler for OneCycleLR {
    fn lr_at(&self, step: usize) -> f32 {
        let init_lr = self.max_lr / self.div_factor.max(1e-6);
        let min_lr = init_lr / self.final_div_factor.max(1e-6);
        let up_steps = ((self.total_steps as f32 * self.pct_start).round() as usize).max(1);
        let s = step.min(self.total_steps);
        if s <= up_steps {
            let p = s as f32 / up_steps as f32;
            let c = 0.5 * (1.0 - (core::f32::consts::PI * p).cos());
            init_lr + (self.max_lr - init_lr) * c
        } else {
            let down = self.total_steps.saturating_sub(up_steps).max(1);
            let p = ((s - up_steps) as f32 / down as f32).clamp(0.0, 1.0);
            let c = 0.5 * (1.0 + (core::f32::consts::PI * p).cos());
            min_lr + (self.max_lr - min_lr) * c
        }
    }
}

/// SGDR Cosine Annealing with Warm Restarts (`torch.optim.lr_scheduler.CosineAnnealingWarmRestarts`).
#[derive(Clone, Copy, Debug)]
pub struct CosineAnnealingWarmRestarts {
    pub base_lr: f32,
    pub eta_min: f32,
    pub t_0: usize,
    pub t_mult: usize,
}

impl LrScheduler for CosineAnnealingWarmRestarts {
    fn lr_at(&self, step: usize) -> f32 {
        let t0 = self.t_0.max(1);
        let tm = self.t_mult.max(1);
        let (mut t_cur, mut t_i) = (step, t0);
        if tm == 1 {
            t_cur %= t0;
        } else {
            while t_cur >= t_i {
                t_cur -= t_i;
                t_i *= tm;
            }
        }
        let cos = 0.5 * (1.0 + (core::f32::consts::PI * t_cur as f32 / t_i as f32).cos());
        self.eta_min + (self.base_lr - self.eta_min) * cos
    }
}

/// Metric-driven plateau scheduler (`torch.optim.lr_scheduler.ReduceLROnPlateau`).
#[derive(Clone, Debug)]
pub struct ReduceLROnPlateau {
    pub lr: f32,
    pub factor: f32,
    pub patience: usize,
    pub min_lr: f32,
    pub threshold: f32,
    pub best: f32,
    pub num_bad_epochs: usize,
}

impl ReduceLROnPlateau {
    pub fn new(initial_lr: f32, factor: f32, patience: usize, min_lr: f32) -> Self {
        Self {
            lr: initial_lr,
            factor,
            patience,
            min_lr,
            threshold: 1e-4,
            best: f32::INFINITY,
            num_bad_epochs: 0,
        }
    }

    /// Updates state with validation metric (lower is better) and returns current LR.
    pub fn step_metric(&mut self, metric: f32) -> f32 {
        if metric < self.best - self.threshold {
            self.best = metric;
            self.num_bad_epochs = 0;
        } else {
            self.num_bad_epochs += 1;
            if self.num_bad_epochs > self.patience {
                self.lr = (self.lr * self.factor).max(self.min_lr);
                self.num_bad_epochs = 0;
            }
        }
        self.lr
    }
}
