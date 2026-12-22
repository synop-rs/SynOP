//! Submodule `diagnostics::suite` (split verbatim from `diagnostics.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_inspect::{
    DiagnosticFinding,
    DiagnosticsSnapshot,
    DiagnosticsSuite,
    GradCheckConfig,
    GradCheckSummary,
    JacobianLayerSummary,
    JacobianLensConfig,
    LayerFlowRatio,
    LayerNormInput,
    NormCheckReport,
    SeverityLevel,
};

use super::{finding_to_dict, inspect_err, layer_health_to_dict};

/// Unified training & numerical diagnostics suite exporting RFC 8259 JSON,
/// Markdown, and self-contained interactive SVG HTML (including Jupyter `_repr_html_()`).
#[pyclass(name = "DiagnosticsSuite")]
pub struct PyDiagnosticsSuite {
    suite: DiagnosticsSuite,
    jac_config: JacobianLensConfig,
    grad_config: GradCheckConfig,
    current_step: u64,
    current_norm_report: Option<NormCheckReport>,
    jacobian_layers: Vec<JacobianLayerSummary>,
    grad_checks: Vec<GradCheckSummary>,
}

impl PyDiagnosticsSuite {
    fn build_snapshot(&self) -> DiagnosticsSnapshot {
        let mut extra_findings: Vec<DiagnosticFinding> = Vec::new();

        for j in &self.jacobian_layers {
            if j.is_exploding {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_exploding",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:+.3}) indicates exploding gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            } else if j.is_vanishing {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Warn,
                    category: "jacobian_vanishing",
                    path_id: j.path_id,
                    message: format!(
                        "layer '{}' Jacobian sigma_max={:.3e} (log={:+.3}) indicates vanishing gain",
                        j.layer_name, j.sigma_max, j.log_sigma_max
                    ),
                });
            }
        }

        for g in &self.grad_checks {
            if !g.passed {
                extra_findings.push(DiagnosticFinding {
                    severity: SeverityLevel::Critical,
                    category: "gradcheck_failed",
                    path_id: g.path_id,
                    message: format!(
                        "gradcheck '{}' failed ({}/{} elements, max_rel_err={:.3e}, cosine={:.6})",
                        g.name, g.num_failed, g.num_checked, g.max_rel_error, g.cosine_similarity
                    ),
                });
            }
        }

        let mut snap = DiagnosticsSnapshot::new(self.current_step, self.suite.model_name());
        if let Some(ref rep) = self.current_norm_report {
            snap = snap.with_norm_report(rep.clone());
        }
        snap.with_jacobian_layers(self.jacobian_layers.clone())
            .with_grad_checks(self.grad_checks.clone())
            .with_findings(extra_findings)
    }
}

#[pymethods]
impl PyDiagnosticsSuite {
    #[new]
    #[pyo3(signature = (model_name="synop_model"))]
    fn new(model_name: &str) -> Self {
        Self {
            suite: DiagnosticsSuite::with_defaults(model_name),
            jac_config: JacobianLensConfig::default(),
            grad_config: GradCheckConfig::default(),
            current_step: 0,
            current_norm_report: None,
            jacobian_layers: Vec::new(),
            grad_checks: Vec::new(),
        }
    }

    #[getter]
    fn model_name(&self) -> &str {
        self.suite.model_name()
    }

    #[getter]
    fn has_critical(&self) -> bool {
        self.build_snapshot().has_critical()
    }

    #[pyo3(signature = (
        step,
        path_id,
        layer_name,
        weights,
        shape=None,
        grads=None,
        updates=None,
        clip_threshold=None,
        activations=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn observe_layer<'py>(
        &mut self,
        py: Python<'py>,
        step: u64,
        path_id: u32,
        layer_name: &str,
        weights: Vec<f32>,
        shape: Option<(usize, usize)>,
        grads: Option<Vec<f32>>,
        updates: Option<Vec<f32>>,
        clip_threshold: Option<f64>,
        activations: Option<Vec<f32>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut input = LayerNormInput::new(path_id, layer_name, &weights);
        if let Some((r, c)) = shape {
            input = input.with_weight_shape(r, c);
        }
        if let Some(ref g) = grads {
            input = input.with_grads(g);
        }
        if let Some(ref u) = updates {
            input = input.with_updates(u);
        }
        if let Some(ref a) = activations {
            input = input.with_activations(a);
        }

        let single_rep = self
            .suite
            .norm_checker_mut()
            .observe_step(step, &[input], clip_threshold)
            .map_err(inspect_err)?;

        let eps = self.suite.norm_checker().config().eps;
        let flow_min = self.suite.norm_checker().config().layer_flow_ratio_min;
        let flow_max = self.suite.norm_checker().config().layer_flow_ratio_max;

        let new_layer = single_rep.layers[0].clone();
        match &mut self.current_norm_report {
            Some(prev) if prev.step == step => {
                // Compute adjacent flow ratio from previous finite-grad layer if applicable.
                if let Some(ref new_gn) = new_layer.grad_norms {
                    if !new_gn.has_non_finite() && new_gn.l2_norm.is_finite() {
                        if let Some((from_name, from_id, from_l2)) =
                            prev.layers.iter().rev().find_map(|l| {
                                let gn = l.grad_norms.as_ref()?;
                                if !gn.has_non_finite() && gn.l2_norm.is_finite() {
                                    Some((l.layer_name.clone(), l.path_id, gn.l2_norm))
                                } else {
                                    None
                                }
                            })
                        {
                            let denom = if new_gn.l2_norm > eps {
                                new_gn.l2_norm
                            } else {
                                eps
                            };
                            let ratio = from_l2 / denom;
                            prev.flow_ratios.push(LayerFlowRatio {
                                from_layer: from_name.clone(),
                                to_layer: new_layer.layer_name.clone(),
                                grad_norm_ratio: ratio,
                            });
                            let severe_min = flow_min * 0.1;
                            let severe_max = flow_max * 10.0;
                            if ratio < severe_min || ratio > severe_max {
                                let kind = if ratio < severe_min {
                                    "vanishing"
                                } else {
                                    "exploding"
                                };
                                prev.inspect_report.push_finding(
                                    SeverityLevel::Critical,
                                    "gradient_flow",
                                    from_id,
                                    format!(
                                        "severe {kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                                        from_name, new_layer.layer_name, ratio, flow_min, flow_max
                                    ),
                                );
                            } else if ratio < flow_min || ratio > flow_max {
                                let kind = if ratio < flow_min {
                                    "vanishing"
                                } else {
                                    "exploding"
                                };
                                prev.inspect_report.push_finding(
                                    SeverityLevel::Warn,
                                    "gradient_flow",
                                    from_id,
                                    format!(
                                        "{kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                                        from_name, new_layer.layer_name, ratio, flow_min, flow_max
                                    ),
                                );
                            }
                        }
                    }
                }

                prev.layers.push(new_layer.clone());
                prev.global_param_l2 = prev.global_param_l2.hypot(single_rep.global_param_l2);
                prev.global_grad_l2 = prev.global_grad_l2.hypot(single_rep.global_grad_l2);
                let with_grads = prev
                    .layers
                    .iter()
                    .filter(|l| l.grad_norms.is_some())
                    .count();
                let clipped = prev.layers.iter().filter(|l| l.clip_saturated).count();
                prev.clip_saturation_rate = if with_grads > 0 {
                    (clipped as f64) / (with_grads as f64)
                } else {
                    0.0
                };
                prev.inspect_report
                    .findings
                    .extend(single_rep.inspect_report.findings.iter().cloned());
            }
            _ => {
                self.current_step = step;
                self.current_norm_report = Some(single_rep.clone());
            }
        }

        let out = layer_health_to_dict(py, &new_layer)?;
        out.set_item("step", step)?;
        out.set_item("has_critical", single_rep.inspect_report.has_critical())?;
        let findings: Vec<Bound<'py, PyDict>> = single_rep
            .inspect_report
            .findings
            .iter()
            .map(|f| finding_to_dict(py, f))
            .collect::<PyResult<Vec<_>>>()?;
        out.set_item("findings", findings)?;
        Ok(out)
    }

    fn record_jacobian(
        &mut self,
        path_id: u32,
        layer_name: String,
        spectrum_dict: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let sigma_max: f64 = spectrum_dict
            .get_item("sigma_max")?
            .ok_or_else(|| PyValueError::new_err("spectrum_dict missing 'sigma_max'"))?
            .extract()?;
        let sigma_min: f64 = match spectrum_dict.get_item("sigma_min")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0.0,
        };
        let condition_number: f64 = match spectrum_dict.get_item("condition_number")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if sigma_min > 0.0 {
                    sigma_max / sigma_min
                } else {
                    f64::INFINITY
                }
            }
        };
        let frobenius_norm: f64 = match spectrum_dict.get_item("frobenius_norm")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                let chi1: Option<f64> = match spectrum_dict.get_item("mean_squared_gain_chi1")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                let in_dim: Option<usize> = match spectrum_dict.get_item("in_dim")? {
                    Some(v) if !v.is_none() => Some(v.extract()?),
                    _ => None,
                };
                match (chi1, in_dim) {
                    (Some(c), Some(n)) => (c * (n as f64)).max(0.0).sqrt(),
                    _ => sigma_max,
                }
            }
        };
        let stable_rank: f64 = match spectrum_dict.get_item("stable_rank")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 1.0,
        };
        let effective_rank: f64 = match spectrum_dict.get_item("effective_rank")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => stable_rank,
        };
        let is_vanishing: bool = match spectrum_dict.get_item("is_vanishing")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => !sigma_max.is_finite() || sigma_max < self.jac_config.vanishing_threshold,
        };
        let is_exploding: bool = match spectrum_dict.get_item("is_exploding")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => !sigma_max.is_finite() || sigma_max > self.jac_config.exploding_threshold,
        };

        let summary = JacobianLayerSummary::new(
            path_id,
            layer_name,
            sigma_max,
            sigma_min,
            condition_number,
            frobenius_norm,
            stable_rank,
            effective_rank,
            is_vanishing,
            is_exploding,
        );
        self.jacobian_layers.push(summary);
        Ok(())
    }

    fn record_grad_check(
        &mut self,
        path_id: u32,
        name: String,
        report_dict: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let passed: bool = report_dict
            .get_item("passed")?
            .ok_or_else(|| PyValueError::new_err("report_dict missing 'passed'"))?
            .extract()?;
        let max_abs_error: f64 = match report_dict.get_item("max_abs_err")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("max_abs_error")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            },
        };
        let max_rel_error: f64 = match report_dict.get_item("max_rel_err")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("max_rel_error")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 0.0,
            },
        };
        let num_checked: usize = match report_dict.get_item("num_elements")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => match report_dict.get_item("num_probes")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => match report_dict.get_item("num_checked")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ => 1,
                },
            },
        };
        let non_finite_count: usize = match report_dict.get_item("non_finite_count")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => 0,
        };
        let num_failed: usize = match report_dict.get_item("num_failed")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if passed {
                    0
                } else {
                    non_finite_count.max(1)
                }
            }
        };
        let cosine_similarity: f64 = match report_dict.get_item("cosine_similarity")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => {
                if passed {
                    1.0
                } else {
                    0.0
                }
            }
        };
        let rtol: f64 = match report_dict.get_item("rtol")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => self.grad_config.rtol,
        };
        let atol: f64 = match report_dict.get_item("atol")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => self.grad_config.atol,
        };

        self.grad_checks.push(GradCheckSummary {
            path_id,
            name,
            passed,
            max_abs_error,
            max_rel_error,
            cosine_similarity,
            num_checked,
            num_failed,
            rtol,
            atol,
        });
        Ok(())
    }

    fn to_json(&self) -> String {
        self.build_snapshot().to_json()
    }

    fn to_markdown(&self) -> String {
        self.build_snapshot().to_markdown()
    }

    fn to_html(&self) -> String {
        self.build_snapshot().to_html()
    }

    fn _repr_html_(&self) -> String {
        self.to_html()
    }
}
