use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::ir::{json_str, FrameworkDialect, SynopCanonicalModel, TranslateResult};

use super::remap::{apply_remap_plan, build_remap_plan, split_qkv_keys};

/// Exact mathematical layout or structural transformation applied to a parameter tensor
/// during cross-framework weight translation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightTransform {
    /// Zero-copy / direct tensor copy with identical memory layout.
    Identity,
    /// 2D matrix transpose `[rows, cols] -> [cols, rows]` (e.g. PyTorch `OutIn` <-> Flax `InOut`).
    Transpose2d { rows: usize, cols: usize },
    /// 4D Conv2d kernel layout conversion `[O, I, kH, kW] -> [kH, kW, I, O]` (PyTorch -> Flax).
    Transpose4dOihwToHwio {
        o: usize,
        i: usize,
        kh: usize,
        kw: usize,
    },
    /// 4D Conv2d kernel layout conversion `[kH, kW, I, O] -> [O, I, kH, kW]` (Flax -> PyTorch).
    Transpose4dHwioToOihw {
        kh: usize,
        kw: usize,
        i: usize,
        o: usize,
    },
    /// Splits a fused QKV projection `[q_dim + k_dim + v_dim, in_dim]` into `(Q, K, V)`.
    SplitFusedQkv {
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        in_dim: usize,
    },
    /// Fuses separate `(Q, K, V)` projections into `[q_dim + k_dim + v_dim, in_dim]`.
    FuseQkv {
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
        in_dim: usize,
    },
    /// Permutes Q/K projection rows from interleaved RoPE `(re_0, im_0, ...)` to split-half
    /// `(re_0..re_{d/2-1}, im_0..im_{d/2-1})` layout (Meta Llama -> HuggingFace).
    RopeInterleavedToHalf {
        num_heads: usize,
        head_dim: usize,
        in_dim: usize,
    },
    /// Permutes Q/K projection rows from split-half RoPE to interleaved RoPE layout
    /// (HuggingFace -> Meta Llama).
    RopeHalfToInterleaved {
        num_heads: usize,
        head_dim: usize,
        in_dim: usize,
    },
    /// Copies tensor data from a canonical tied source parameter key (e.g. tied `lm_head` <-> `embed_tokens`).
    TiedAlias { source_key: String },
}

impl WeightTransform {
    /// Returns a stable canonical tag name for this transform variant.
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Transpose2d { .. } => "transpose_2d",
            Self::Transpose4dOihwToHwio { .. } => "transpose_4d_oihw_to_hwio",
            Self::Transpose4dHwioToOihw { .. } => "transpose_4d_hwio_to_oihw",
            Self::SplitFusedQkv { .. } => "split_fused_qkv",
            Self::FuseQkv { .. } => "fuse_qkv",
            Self::RopeInterleavedToHalf { .. } => "rope_interleaved_to_half",
            Self::RopeHalfToInterleaved { .. } => "rope_half_to_interleaved",
            Self::TiedAlias { .. } => "tied_alias",
        }
    }
}

/// Single entry in a [`WeightRemapPlan`] describing key, shape, and layout transformation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightRemapEntry {
    pub source_key: String,
    pub target_key: String,
    pub source_shape: Vec<i64>,
    pub target_shape: Vec<i64>,
    pub transform: WeightTransform,
}

/// Complete, auditable weight remapping plan from a canonical SynOP model to a target framework.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightRemapPlan {
    pub model_name: String,
    pub source_dialect: FrameworkDialect,
    pub target_dialect: FrameworkDialect,
    pub entries: Vec<WeightRemapEntry>,
}

impl WeightRemapPlan {
    /// Serializes this remap plan into strict RFC 8259 JSON (zero external crates).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.entries.len().saturating_mul(160));
        let _ = write!(
            out,
            "{{\"model_name\":{},\"source_dialect\":{},\"target_dialect\":{},\"entries\":[",
            json_str(&self.model_name),
            json_str(self.source_dialect.as_str()),
            json_str(self.target_dialect.as_str()),
        );
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_remap_entry_json(&mut out, entry);
        }
        out.push_str("]}");
        out
    }

    /// Emits a standalone, runnable Python 3 safetensors weight remapping script using NumPy
    /// and `safetensors.numpy`.
    pub fn to_python_script(&self) -> String {
        let mut out = String::with_capacity(2048 + self.entries.len().saturating_mul(180));
        let _ = writeln!(out, "#!/usr/bin/env python3");
        let _ = writeln!(
            out,
            "\"\"\"Auto-generated SynOP WeightRemapPlan script for model `{}` ({} -> {}).\"\"\"",
            self.model_name,
            self.source_dialect.as_str(),
            self.target_dialect.as_str(),
        );
        let _ = writeln!(out, "import sys");
        let _ = writeln!(out, "import numpy as np");
        let _ = writeln!(out, "from safetensors.numpy import load_file, save_file");
        let _ = writeln!(out);
        let _ = writeln!(out, "def _check_finite(name: str, arr: np.ndarray) -> np.ndarray:");
        let _ = writeln!(out, "    if not np.all(np.isfinite(arr)):");
        let _ = writeln!(
            out,
            "        raise ValueError(f\"non-finite element detected in tensor '{{name}}'\")"
        );
        let _ = writeln!(out, "    return np.ascontiguousarray(arr)");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "def _rope_interleaved_to_half(w: np.ndarray, num_heads: int, head_dim: int, in_dim: int) -> np.ndarray:"
        );
        let _ = writeln!(
            out,
            "    return np.ascontiguousarray(w.reshape(num_heads, head_dim // 2, 2, in_dim).transpose(0, 2, 1, 3).reshape(num_heads * head_dim, in_dim))"
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "def _rope_half_to_interleaved(w: np.ndarray, num_heads: int, head_dim: int, in_dim: int) -> np.ndarray:"
        );
        let _ = writeln!(
            out,
            "    return np.ascontiguousarray(w.reshape(num_heads, 2, head_dim // 2, in_dim).transpose(0, 2, 1, 3).reshape(num_heads * head_dim, in_dim))"
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "def remap_weights(src_path: str, dst_path: str) -> None:");
        let _ = writeln!(out, "    src = load_file(src_path)");
        let _ = writeln!(out, "    dst = {{}}");

        for entry in &self.entries {
            let sk = py_str(&entry.source_key);
            let tk = py_str(&entry.target_key);
            match &entry.transform {
                WeightTransform::Identity => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, src[{sk}].copy())"
                    );
                }
                WeightTransform::Transpose2d { rows, cols } => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, src[{sk}].reshape({rows}, {cols}).T)"
                    );
                }
                WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw } => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, np.transpose(src[{sk}].reshape({o}, {i}, {kh}, {kw}), (2, 3, 1, 0)))"
                    );
                }
                WeightTransform::Transpose4dHwioToOihw { kh, kw, i, o } => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, np.transpose(src[{sk}].reshape({kh}, {kw}, {i}, {o}), (3, 2, 0, 1)))"
                    );
                }
                WeightTransform::SplitFusedQkv {
                    q_dim,
                    k_dim,
                    v_dim,
                    in_dim,
                } => {
                    let (qk, kk, vk) = split_qkv_keys(&entry.target_key);
                    let qks = py_str(&qk);
                    let kks = py_str(&kk);
                    let vks = py_str(&vk);
                    let total_rows = q_dim.saturating_add(*k_dim).saturating_add(*v_dim);
                    let q_end = *q_dim;
                    let k_end = q_dim.saturating_add(*k_dim);
                    let _ = writeln!(
                        out,
                        "    _qkv = _check_finite({sk}, src[{sk}].reshape({total_rows}, {in_dim}))"
                    );
                    let _ = writeln!(
                        out,
                        "    dst[{qks}] = _check_finite({qks}, _qkv[0:{q_end}, :])"
                    );
                    let _ = writeln!(
                        out,
                        "    dst[{kks}] = _check_finite({kks}, _qkv[{q_end}:{k_end}, :])"
                    );
                    let _ = writeln!(
                        out,
                        "    dst[{vks}] = _check_finite({vks}, _qkv[{k_end}:{total_rows}, :])"
                    );
                }
                WeightTransform::FuseQkv {
                    q_dim,
                    k_dim,
                    v_dim,
                    in_dim,
                } => {
                    let (qk, kk, vk) = split_qkv_keys(&entry.source_key);
                    let qks = py_str(&qk);
                    let kks = py_str(&kk);
                    let vks = py_str(&vk);
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, np.concatenate([src[{qks}].reshape({q_dim}, {in_dim}), src[{kks}].reshape({k_dim}, {in_dim}), src[{vks}].reshape({v_dim}, {in_dim})], axis=0))"
                    );
                }
                WeightTransform::RopeInterleavedToHalf {
                    num_heads,
                    head_dim,
                    in_dim,
                } => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, _rope_interleaved_to_half(src[{sk}], {num_heads}, {head_dim}, {in_dim}))"
                    );
                }
                WeightTransform::RopeHalfToInterleaved {
                    num_heads,
                    head_dim,
                    in_dim,
                } => {
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, _rope_half_to_interleaved(src[{sk}], {num_heads}, {head_dim}, {in_dim}))"
                    );
                }
                WeightTransform::TiedAlias { source_key } => {
                    let ak = py_str(source_key);
                    let _ = writeln!(
                        out,
                        "    dst[{tk}] = _check_finite({tk}, src[{ak}].copy())"
                    );
                }
            }
        }

        let _ = writeln!(out, "    save_file(dst, dst_path)");
        let _ = writeln!(out);
        let _ = writeln!(out, "if __name__ == \"__main__\":");
        let _ = writeln!(out, "    if len(sys.argv) != 3:");
        let _ = writeln!(
            out,
            "        raise SystemExit(\"Usage: remap.py <input.safetensors> <output.safetensors>\")"
        );
        let _ = writeln!(out, "    remap_weights(sys.argv[1], sys.argv[2])");
        out
    }
}

/// Facade namespace for SynOP cross-framework weight & layout translation.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeightTranslator;

impl WeightTranslator {
    /// Builds a [`WeightRemapPlan`] mapping canonical SynOP parameters to `target`.
    pub fn build_remap_plan(
        model: &SynopCanonicalModel,
        target: FrameworkDialect,
    ) -> WeightRemapPlan {
        build_remap_plan(model, target)
    }

    /// Executes a [`WeightRemapPlan`] over concrete `f32` source tensors, validating shapes
    /// and enforcing zero non-finite corruption.
    pub fn apply_remap_plan(
        plan: &WeightRemapPlan,
        source_tensors: &BTreeMap<String, (Vec<i64>, Vec<f32>)>,
    ) -> TranslateResult<BTreeMap<String, (Vec<i64>, Vec<f32>)>> {
        apply_remap_plan(plan, source_tensors)
    }
}

fn write_i64_slice_json(out: &mut String, xs: &[i64]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
}

fn write_remap_entry_json(out: &mut String, e: &WeightRemapEntry) {
    let _ = write!(
        out,
        "{{\"source_key\":{},\"target_key\":{},\"source_shape\":",
        json_str(&e.source_key),
        json_str(&e.target_key),
    );
    write_i64_slice_json(out, &e.source_shape);
    out.push_str(",\"target_shape\":");
    write_i64_slice_json(out, &e.target_shape);
    let _ = write!(out, ",\"transform\":{{\"kind\":{}", json_str(e.transform.kind_str()));
    match &e.transform {
        WeightTransform::Identity => {}
        WeightTransform::Transpose2d { rows, cols } => {
            let _ = write!(out, ",\"rows\":{rows},\"cols\":{cols}");
        }
        WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw } => {
            let _ = write!(out, ",\"o\":{o},\"i\":{i},\"kh\":{kh},\"kw\":{kw}");
        }
        WeightTransform::Transpose4dHwioToOihw { kh, kw, i, o } => {
            let _ = write!(out, ",\"kh\":{kh},\"kw\":{kw},\"i\":{i},\"o\":{o}");
        }
        WeightTransform::SplitFusedQkv {
            q_dim,
            k_dim,
            v_dim,
            in_dim,
        }
        | WeightTransform::FuseQkv {
            q_dim,
            k_dim,
            v_dim,
            in_dim,
        } => {
            let _ = write!(
                out,
                ",\"q_dim\":{q_dim},\"k_dim\":{k_dim},\"v_dim\":{v_dim},\"in_dim\":{in_dim}"
            );
        }
        WeightTransform::RopeInterleavedToHalf {
            num_heads,
            head_dim,
            in_dim,
        }
        | WeightTransform::RopeHalfToInterleaved {
            num_heads,
            head_dim,
            in_dim,
        } => {
            let _ = write!(
                out,
                ",\"num_heads\":{num_heads},\"head_dim\":{head_dim},\"in_dim\":{in_dim}"
            );
        }
        WeightTransform::TiedAlias { source_key } => {
            let _ = write!(out, ",\"source_key\":{}", json_str(source_key));
        }
    }
    out.push_str("}}");
}

fn py_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
