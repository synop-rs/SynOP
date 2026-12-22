// ============================================================================
// Unit Tests (including strict RFC 8259 JSON parser validation)
// ============================================================================

use crate::norm_checker::LayerNormInput;
use crate::telemetry_reports::{DiagnosticFinding, SeverityLevel};

use super::*;

/// Strict zero-dependency RFC 8259 recursive-descent JSON validator for tests.
struct JsonValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonValidator<'a> {
    fn validate(input: &'a str) -> Result<(), String> {
        let mut v = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        v.skip_ws();
        v.parse_value()?;
        v.skip_ws();
        if v.pos != v.bytes.len() {
            return Err(format!("trailing bytes at offset {}", v.pos));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string(),
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", lit, self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<(), String> {
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at {}", self.pos));
            }
            self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            self.parse_value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                other => return Err(format!("expected ',' or '}}' got {other:?} at {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<(), String> {
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.parse_value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                other => return Err(format!("expected ',' or ']' got {other:?} at {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<(), String> {
        self.pos += 1; // '"'
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(());
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte 0x{b:02x} at {}", self.pos));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| "unterminated escape".to_string())?;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                    b'u' => {
                        self.pos += 1;
                        for _ in 0..4 {
                            let h = self.peek().ok_or_else(|| "short unicode escape".to_string())?;
                            if !h.is_ascii_hexdigit() {
                                return Err(format!("invalid hex in \\u at {}", self.pos));
                            }
                            self.pos += 1;
                        }
                    }
                    _ => return Err(format!("invalid escape 0x{esc:02x} at {}", self.pos)),
                }
            } else {
                self.pos += 1;
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_number(&mut self) -> Result<(), String> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number integer part at {}", self.pos)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("expected digit after '.' at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("expected exponent digit at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }
}

fn sample_snapshot() -> DiagnosticsSnapshot {
    let mut suite = DiagnosticsSuite::with_defaults("SynOP-Transformer-Tiny");
    let w0 = [1.0f32, 0.2, -0.3, 0.8];
    let g0 = [0.05f32, -0.04, 0.02, 0.03];
    let u0 = [0.001f32, -0.001, 0.0005, 0.0008];

    let w1 = [0.5f32, -0.5, 0.5, 0.5];
    let g1 = [0.06f32, 0.01, -0.02, 0.04];
    let u1 = [0.2f32, 0.2, 0.2, 0.2]; // Critical update/weight > 0.1

    let inputs = [
        LayerNormInput::new(10, "blocks.0.qkv", &w0)
            .with_weight_shape(2, 2)
            .with_grads(&g0)
            .with_updates(&u0),
        LayerNormInput::new(11, "blocks.0.mlp", &w1)
            .with_weight_shape(2, 2)
            .with_grads(&g1)
            .with_updates(&u1),
    ];

    let jacs = vec![
        JacobianLayerSummary::new(10, "blocks.0.qkv", 1.15, 0.72, 1.60, 1.36, 1.40, 1.95, false, false),
        JacobianLayerSummary::new(11, "blocks.0.mlp", 8.50, 0.05, 170.0, 8.52, 1.01, 1.12, false, true),
    ];
    let gcs = vec![
        GradCheckSummary {
            path_id: 10,
            name: "qkv_linear".to_string(),
            passed: true,
            max_abs_error: 1.2e-6,
            max_rel_error: 3.4e-6,
            cosine_similarity: 0.999999,
            num_checked: 32,
            num_failed: 0,
            rtol: 1e-3,
            atol: 1e-5,
        },
        GradCheckSummary {
            path_id: 11,
            name: "mlp_gelu".to_string(),
            passed: false,
            max_abs_error: 4.5e-2,
            max_rel_error: 1.8e-1,
            cosine_similarity: 0.912345,
            num_checked: 32,
            num_failed: 4,
            rtol: 1e-3,
            atol: 1e-5,
        },
    ];

    suite
        .run_step(42, &inputs, Some(1.0), jacs, gcs, Vec::new())
        .expect("run_step ok")
}

#[test]
fn test_json_export_is_strict_rfc8259_including_adversarial_and_non_finite() {
    let mut snap = sample_snapshot();
    // Inject adversarial strings & non-finite floats
    snap.model_name = "Model \"Alpha\" \\ \n\t \x07 <script>".to_string();
    snap.jacobian_layers.push(JacobianLayerSummary {
        path_id: 99,
        layer_name: "nan|layer\n\"bad\"".to_string(),
        sigma_max: f64::NAN,
        sigma_min: f64::NEG_INFINITY,
        condition_number: f64::INFINITY,
        frobenius_norm: -0.0,
        stable_rank: 1.0,
        effective_rank: 1.0,
        log_sigma_max: f64::NAN,
        is_vanishing: false,
        is_exploding: true,
    });

    let json = snap.to_json();
    JsonValidator::validate(&json).expect("output must be valid RFC 8259 JSON");
    assert!(!json.contains("NaN"));
    assert!(!json.contains("Infinity"));
    assert!(json.contains("\"step\":42"));
    assert!(json.contains("\"gradcheck_failed\""));
}

#[test]
fn test_markdown_export_tables_and_escaping() {
    let mut snap = sample_snapshot();
    snap.findings.push(DiagnosticFinding {
        severity: SeverityLevel::Info,
        category: "note",
        path_id: 7,
        message: "pipe | and\nnewline".to_string(),
    });

    let md = snap.to_markdown();
    assert!(md.contains("# SynOP Diagnostics Report"));
    assert!(md.contains("## Layer Norms & Update Ratios"));
    assert!(md.contains("## Adjacent Layer Gradient Flow"));
    assert!(md.contains("## Jacobian Spectrum"));
    assert!(md.contains("## Gradient Verification (GradCheck)"));
    assert!(md.contains("blocks.0.qkv"));
    assert!(md.contains("PASS"));
    assert!(md.contains("FAIL"));
    // Pipe inside table cell must be escaped
    assert!(md.contains("pipe \\| and newline"));
}

#[test]
fn test_html_export_self_contained_svg_and_xss_safe() {
    let mut snap = sample_snapshot();
    snap.model_name = "Model<script>alert(1)</script>".to_string();

    let html = snap.to_html();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("<svg "));
    assert!(html.contains("filterFindings("));
    assert!(html.contains("applyFilters()"));
    // Zero external URLs / CDN links
    assert!(!html.contains("http://"));
    assert!(!html.contains("https://"));
    // Dynamic model name is strictly HTML-escaped
    assert!(!html.contains("Model<script>alert(1)</script>"));
    assert!(html.contains("Model&lt;script&gt;alert(1)&lt;/script&gt;"));
}

#[test]
fn test_diagnostics_suite_history_and_empty_exports() {
    let mut suite = DiagnosticsSuite::with_defaults("test-net").with_max_history(2);
    assert!(suite.export_latest_json().is_err());
    assert!(suite.export_latest_markdown().is_err());
    assert!(suite.export_latest_html().is_err());

    let w = [1.0f32, 2.0, 3.0, 4.0];
    let input = LayerNormInput::new(1, "l0", &w);
    for step in 0..4 {
        let snap = suite
            .run_step(step, &[input], None, Vec::new(), Vec::new(), Vec::new())
            .expect("step ok");
        assert_eq!(snap.step, step);
    }
    assert_eq!(suite.history().len(), 2);
    assert_eq!(suite.latest().expect("latest").step, 3);
    assert!(suite.export_latest_json().is_ok());
    assert!(suite.export_latest_markdown().is_ok());
    assert!(suite.export_latest_html().is_ok());
    assert_eq!(suite.latest().expect("latest").norm_summaries().len(), 1);
}
