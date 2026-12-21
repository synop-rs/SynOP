//! Classes `146`–`148` — Hardware Telemetry Collector, 48B `HwTelemetrySample` &
//! Structured Anomaly / Diagnostic Reports (`InspectReport`).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use synop_hal::DeviceHandle;

/// Class `146` `HwTelemetrySample`: `#[repr(C)]`, **EXACT 48B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HwTelemetrySample {
    pub timestamp_ns: u64,
    pub device: DeviceHandle,
    pub allocated_bytes: u64,
    pub peak_bytes: u64,
    pub kernel_launches: u64,
    pub elapsed_us: u64,
}

const _: () = {
    assert!(core::mem::size_of::<HwTelemetrySample>() == 48);
    assert!(core::mem::align_of::<HwTelemetrySample>() == 8);
};

/// Bounded ring collector for monotonic timing & device memory watermarks (zero GPU sync overhead).
pub struct TelemetryCollector {
    origin: Instant,
    max_samples: usize,
    ring: Mutex<VecDeque<HwTelemetrySample>>,
}

impl TelemetryCollector {
    pub fn new(max_samples: usize) -> Self {
        Self {
            origin: Instant::now(),
            max_samples: max_samples.max(1),
            ring: Mutex::new(VecDeque::with_capacity(max_samples.min(1024))),
        }
    }

    pub fn record(
        &self,
        device: DeviceHandle,
        allocated_bytes: u64,
        peak_bytes: u64,
        kernel_launches: u64,
        elapsed_us: u64,
    ) -> HwTelemetrySample {
        let sample = HwTelemetrySample {
            timestamp_ns: self.origin.elapsed().as_nanos() as u64,
            device,
            allocated_bytes,
            peak_bytes,
            kernel_launches,
            elapsed_us,
        };
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if r.len() >= self.max_samples {
            r.pop_front();
        }
        r.push_back(sample);
        sample
    }

    pub fn snapshot(&self) -> Vec<HwTelemetrySample> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
    }

    pub fn max_peak_bytes(&self) -> u64 {
        self.ring
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|s| s.peak_bytes)
            .max()
            .unwrap_or(0)
    }
}

/// Diagnostic finding severity level.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeverityLevel {
    Info = 0,
    Warn = 1,
    Critical = 2,
}

#[derive(Debug, Clone)]
pub struct DiagnosticFinding {
    pub severity: SeverityLevel,
    pub category: &'static str,
    pub path_id: u32,
    pub message: String,
}

/// Class `148` aggregated inspection report.
#[derive(Debug, Clone, Default)]
pub struct InspectReport {
    pub step_index: u64,
    pub findings: Vec<DiagnosticFinding>,
    pub telemetry_samples: Vec<HwTelemetrySample>,
}

impl InspectReport {
    pub fn new(step_index: u64) -> Self {
        Self {
            step_index,
            findings: Vec::new(),
            telemetry_samples: Vec::new(),
        }
    }

    pub fn push_finding(
        &mut self,
        severity: SeverityLevel,
        category: &'static str,
        path_id: u32,
        message: impl Into<String>,
    ) {
        self.findings.push(DiagnosticFinding {
            severity,
            category,
            path_id,
            message: message.into(),
        });
    }

    pub fn has_critical(&self) -> bool {
        self.findings
            .iter()
            .any(|f| f.severity == SeverityLevel::Critical)
    }

    pub fn count_by_severity(&self, sev: SeverityLevel) -> usize {
        self.findings.iter().filter(|f| f.severity == sev).count()
    }

    /// Records a structured `Critical` alert when `NaN` or `±Inf` values are observed.
    pub fn push_non_finite_warning(
        &mut self,
        path_id: u32,
        label: &str,
        nan_count: u64,
        inf_count: u64,
    ) {
        if nan_count == 0 && inf_count == 0 {
            return;
        }
        self.push_finding(
            SeverityLevel::Critical,
            "non_finite_detected",
            path_id,
            format!(
                "non-finite values detected in '{label}': nan_count={nan_count}, inf_count={inf_count}"
            ),
        );
    }

    /// Records a structured `Warn` alert when a tensor magnitude exceeds an overflow threshold.
    pub fn push_overflow_warning(
        &mut self,
        path_id: u32,
        label: &str,
        observed_max_abs: f64,
        limit: f64,
    ) {
        if !observed_max_abs.is_finite() || observed_max_abs > limit {
            self.push_finding(
                SeverityLevel::Warn,
                "overflow_risk",
                path_id,
                format!(
                    "overflow risk in '{label}': max_abs={observed_max_abs:.3e} exceeds threshold={limit:.3e}"
                ),
            );
        }
    }

    /// Formats all findings at or above `min_severity` as single-line human/machine warnings.
    pub fn warning_messages(&self, min_severity: SeverityLevel) -> Vec<String> {
        self.findings
            .iter()
            .filter(|f| f.severity >= min_severity)
            .map(|f| {
                let tag = match f.severity {
                    SeverityLevel::Info => "INFO",
                    SeverityLevel::Warn => "WARN",
                    SeverityLevel::Critical => "CRITICAL",
                };
                format!(
                    "[SYNOP {tag}] step={} cat={} path={}: {}",
                    self.step_index, f.category, f.path_id, f.message
                )
            })
            .collect()
    }

    /// Joins formatted warnings at or above `min_severity` with `\n`.
    pub fn format_warnings(&self, min_severity: SeverityLevel) -> String {
        self.warning_messages(min_severity).join("\n")
    }

    /// Invokes `on_warning(severity, formatted_line)` for each finding at or above `min_severity`.
    pub fn emit_findings_to_callback<F: FnMut(SeverityLevel, &str)>(
        &self,
        min_severity: SeverityLevel,
        mut on_warning: F,
    ) -> usize {
        let mut emitted = 0usize;
        for f in self.findings.iter().filter(|f| f.severity >= min_severity) {
            let tag = match f.severity {
                SeverityLevel::Info => "INFO",
                SeverityLevel::Warn => "WARN",
                SeverityLevel::Critical => "CRITICAL",
            };
            let line = format!(
                "[SYNOP {tag}] step={} cat={} path={}: {}",
                self.step_index, f.category, f.path_id, f.message
            );
            on_warning(f.severity, &line);
            emitted += 1;
        }
        emitted
    }

    /// Writes formatted warnings at or above `min_severity` to `stderr` (never panics).
    pub fn emit_warnings_stderr(&self, min_severity: SeverityLevel) -> usize {
        use std::io::Write;
        let lines = self.warning_messages(min_severity);
        if lines.is_empty() {
            return 0;
        }
        let mut err = std::io::stderr().lock();
        let mut emitted = 0usize;
        for line in &lines {
            if writeln!(err, "{line}").is_ok() {
                emitted += 1;
            }
        }
        let _ = err.flush();
        emitted
    }
}

/// Returns `true` when `SYNOP_WARN_NON_FINITE` is set to a truthy value (`1`, `true`, `yes`, `on`).
/// Checked only on fault/diagnostic step boundaries (zero hot-path overhead).
pub fn env_warn_non_finite_enabled() -> bool {
    match std::env::var("SYNOP_WARN_NON_FINITE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}
