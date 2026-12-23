//! Layer 6 Mathematical Domain Guard Callback (`DomainGuardCallback`).
//!
//! Connects Layer 3 (`synop-math::DomainAuditReport` / `MathDomainController`) into Layer 6
//! training and RL loops via the open [`Callback`] SPI: audits parameter axioms on `StepEnd`,
//! optionally invokes manifold projection repair, and halts training on unrecoverable violations.

use std::sync::{Arc, Mutex};

use synop_math::DomainAuditReport;

use crate::core::callback::{Callback, CallbackAction, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult};

/// Closure auditing model parameters at `step` and returning an L3 [`DomainAuditReport`].
pub type DomainAuditFn = Arc<dyn Fn(usize) -> Result<DomainAuditReport, String> + Send + Sync>;

/// Optional closure repairing drifted Riemannian parameters at `step`, returning repaired count.
pub type DomainRepairFn = Arc<dyn Fn(usize) -> Result<usize, String> + Send + Sync>;

/// Configuration for [`DomainGuardCallback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomainGuardConfig {
    /// Run audit every `audit_every_steps` (clamped to >= 1).
    pub audit_every_steps: usize,
    /// When `true` and a `repair_fn` is provided, automatically repair drifted parameters on violation.
    pub auto_repair: bool,
    /// Request `CallbackAction::StopTraining` if a violation remains unresolved after audit/repair.
    pub stop_on_violation: bool,
}

impl Default for DomainGuardConfig {
    fn default() -> Self {
        Self {
            audit_every_steps: 1,
            auto_repair: true,
            stop_on_violation: true,
        }
    }
}

/// Recorded audit/repair snapshot for one audited step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainGuardRecord {
    pub step: usize,
    pub initially_valid: bool,
    pub final_valid: bool,
    pub violation_count: usize,
    pub repaired_count: usize,
}

/// Layer 6 [`Callback`] enforcing Layer 3 mathematical domain invariants across training loops.
pub struct DomainGuardCallback {
    config: DomainGuardConfig,
    audit_fn: DomainAuditFn,
    repair_fn: Option<DomainRepairFn>,
    records: Mutex<Vec<DomainGuardRecord>>,
}

impl DomainGuardCallback {
    pub fn new(
        config: DomainGuardConfig,
        audit_fn: DomainAuditFn,
        repair_fn: Option<DomainRepairFn>,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            audit_fn,
            repair_fn,
            records: Mutex::new(Vec::new()),
        })
    }

    pub fn history(&self) -> Vec<DomainGuardRecord> {
        self.records.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Callback for DomainGuardCallback {
    fn on_event(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction> {
        let TrainEvent::StepEnd { step, .. } = event else {
            return Ok(CallbackAction::Continue);
        };
        let every = self.config.audit_every_steps.max(1);
        if step % every != 0 {
            return Ok(CallbackAction::Continue);
        }

        let report = (self.audit_fn)(step)
            .map_err(|msg| FrameworkError::NumericalError(format!("DomainGuardCallback audit failed: {msg}")))?;
        let initially_valid = report.all_valid;
        let mut final_valid = initially_valid;
        let mut violation_count = report.violations().len();
        let mut repaired_count = 0usize;

        if !initially_valid && self.config.auto_repair {
            if let Some(repair) = self.repair_fn.as_ref() {
                repaired_count = repair(step).map_err(|msg| {
                    FrameworkError::NumericalError(format!("DomainGuardCallback repair failed: {msg}"))
                })?;
                let post = (self.audit_fn)(step).map_err(|msg| {
                    FrameworkError::NumericalError(format!(
                        "DomainGuardCallback post-repair audit failed: {msg}"
                    ))
                })?;
                final_valid = post.all_valid;
                violation_count = post.violations().len();
            }
        }

        self.records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(DomainGuardRecord {
                step,
                initially_valid,
                final_valid,
                violation_count,
                repaired_count,
            });

        if !final_valid && self.config.stop_on_violation {
            Ok(CallbackAction::StopTraining)
        } else {
            Ok(CallbackAction::Continue)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use synop_math::{DomainAuditEntry, MathBranch, ParamId};

    use super::*;
    use crate::core::config::MetricMap;

    #[test]
    fn domain_guard_callback_repairs_drift_and_stops_on_unrecoverable_violation() {
        let drifted = Arc::new(AtomicBool::new(true));
        let d_audit = Arc::clone(&drifted);
        let d_repair = Arc::clone(&drifted);
        let pid = ParamId::next();

        let audit_fn: DomainAuditFn = Arc::new(move |_| {
            let ok = !d_audit.load(Ordering::Relaxed);
            Ok(DomainAuditReport {
                all_valid: ok,
                entries: vec![DomainAuditEntry {
                    param_id: pid,
                    param_name: "head.sphere".to_string(),
                    space_name: "Manifold::Sphere",
                    branch: MathBranch::Geometry,
                    valid: ok,
                }],
            })
        });
        let repair_fn: DomainRepairFn = Arc::new(move |_| {
            d_repair.store(false, Ordering::Relaxed);
            Ok(1)
        });

        let cb = DomainGuardCallback::new(
            DomainGuardConfig::default(),
            Arc::clone(&audit_fn),
            Some(repair_fn),
        );
        let metrics = MetricMap::new();
        let act = cb
            .on_event(TrainEvent::StepEnd {
                step: 1,
                metrics: &metrics,
            })
            .unwrap();
        assert_eq!(act, CallbackAction::Continue);
        let hist = cb.history();
        assert_eq!(hist.len(), 1);
        assert!(!hist[0].initially_valid && hist[0].final_valid && hist[0].repaired_count == 1);

        // Without repair_fn, violation triggers StopTraining
        drifted.store(true, Ordering::Relaxed);
        let strict_cb = DomainGuardCallback::new(DomainGuardConfig::default(), audit_fn, None);
        let act2 = strict_cb
            .on_event(TrainEvent::StepEnd {
                step: 2,
                metrics: &metrics,
            })
            .unwrap();
        assert_eq!(act2, CallbackAction::StopTraining);
    }
}
