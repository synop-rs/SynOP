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
}
