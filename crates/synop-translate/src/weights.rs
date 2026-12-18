//! Bidirectional Weight & Tensor Layout Translator (`WeightTranslator`) for the SynOP Hub.
//!
//! Converts canonical SynOP parameter tensors (`OutIn` linear weights, `Oihw` Conv2d kernels,
//! unfused Q/K/V projections, canonical RoPE layout) across PyTorch, HuggingFace `transformers`,
//! JAX (`flax.linen` / `flax.nnx` / pure JAX), and SynOP Rust/Python dialects, with exact
//! overflow-checked layout algebra and executable Python safetensors remapping script emission.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and zero `partial_cmp`.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::ir::{
    json_str, FrameworkDialect, LayerKind, ParamRole, ParamSpec, SynopCanonicalModel, TensorLayout,
    TranslateError, TranslateResult,
};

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

// ============================================================================
// Exact Tensor Layout Algebra (Overflow-Checked & Length-Validated)
// ============================================================================

fn checked_mul2(a: usize, b: usize, ctx: &str) -> TranslateResult<usize> {
    a.checked_mul(b).ok_or_else(|| {
        TranslateError::InvalidArgument(format!("{ctx}: shape product overflows usize ({a} * {b})"))
    })
}

fn checked_mul3(a: usize, b: usize, c: usize, ctx: &str) -> TranslateResult<usize> {
    checked_mul2(a, b, ctx).and_then(|ab| checked_mul2(ab, c, ctx))
}

fn checked_mul4(a: usize, b: usize, c: usize, d: usize, ctx: &str) -> TranslateResult<usize> {
    checked_mul2(a, b, ctx)
        .and_then(|ab| checked_mul2(ab, c, ctx))
        .and_then(|abc| checked_mul2(abc, d, ctx))
}

/// Exact 2D transpose `[rows, cols] -> [cols, rows]`.
pub fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize) -> TranslateResult<Vec<f32>> {
    let total = checked_mul2(rows, cols, "transpose_2d_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_2d_f32 length mismatch: expected {rows}*{cols}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_base + c];
        }
    }
    Ok(dst)
}

/// Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -> [kH, kW, I, O]`.
pub fn transpose_oihw_to_hwio_f32(
    src: &[f32],
    o: usize,
    i: usize,
    kh: usize,
    kw: usize,
) -> TranslateResult<Vec<f32>> {
    let total = checked_mul4(o, i, kh, kw, "transpose_oihw_to_hwio_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_oihw_to_hwio_f32 length mismatch: expected {o}*{i}*{kh}*{kw}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for oo in 0..o {
        for ii in 0..i {
            for h in 0..kh {
                for w in 0..kw {
                    let src_idx = ((oo * i + ii) * kh + h) * kw + w;
                    let dst_idx = ((h * kw + w) * i + ii) * o + oo;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    Ok(dst)
}

/// Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -> [O, I, kH, kW]`.
pub fn transpose_hwio_to_oihw_f32(
    src: &[f32],
    kh: usize,
    kw: usize,
    i: usize,
    o: usize,
) -> TranslateResult<Vec<f32>> {
    let total = checked_mul4(kh, kw, i, o, "transpose_hwio_to_oihw_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_hwio_to_oihw_f32 length mismatch: expected {kh}*{kw}*{i}*{o}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for h in 0..kh {
        for w in 0..kw {
            for ii in 0..i {
                for oo in 0..o {
                    let src_idx = ((h * kw + w) * i + ii) * o + oo;
                    let dst_idx = ((oo * i + ii) * kh + h) * kw + w;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    Ok(dst)
}

/// Splits a fused QKV projection `[q_dim + k_dim + v_dim, in_dim]` into `(Q, K, V)`.
pub fn split_fused_qkv_f32(
    fused: &[f32],
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> TranslateResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let q_len = checked_mul2(q_dim, in_dim, "split_fused_qkv_f32(q)")?;
    let k_len = checked_mul2(k_dim, in_dim, "split_fused_qkv_f32(k)")?;
    let v_len = checked_mul2(v_dim, in_dim, "split_fused_qkv_f32(v)")?;
    let qk_len = q_len.checked_add(k_len).ok_or_else(|| {
        TranslateError::InvalidArgument("split_fused_qkv_f32: q_len + k_len overflows usize".to_owned())
    })?;
    let total = qk_len.checked_add(v_len).ok_or_else(|| {
        TranslateError::InvalidArgument("split_fused_qkv_f32: total length overflows usize".to_owned())
    })?;
    if fused.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "split_fused_qkv_f32 length mismatch: expected ({q_dim}+{k_dim}+{v_dim})*{in_dim}={total}, got {}",
            fused.len()
        )));
    }
    let q = fused[0..q_len].to_vec();
    let k = fused[q_len..qk_len].to_vec();
    let v = fused[qk_len..total].to_vec();
    Ok((q, k, v))
}

/// Fuses separate `(Q, K, V)` projections into a single `[q_dim + k_dim + v_dim, in_dim]` tensor.
pub fn fuse_qkv_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    let q_len = checked_mul2(q_dim, in_dim, "fuse_qkv_f32(q)")?;
    let k_len = checked_mul2(k_dim, in_dim, "fuse_qkv_f32(k)")?;
    let v_len = checked_mul2(v_dim, in_dim, "fuse_qkv_f32(v)")?;
    if q.len() != q_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 Q length mismatch: expected {q_len}, got {}",
            q.len()
        )));
    }
    if k.len() != k_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 K length mismatch: expected {k_len}, got {}",
            k.len()
        )));
    }
    if v.len() != v_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 V length mismatch: expected {v_len}, got {}",
            v.len()
        )));
    }
    let total = q_len
        .checked_add(k_len)
        .and_then(|s| s.checked_add(v_len))
        .ok_or_else(|| {
            TranslateError::InvalidArgument("fuse_qkv_f32: total length overflows usize".to_owned())
        })?;
    let mut fused = Vec::with_capacity(total);
    fused.extend_from_slice(q);
    fused.extend_from_slice(k);
    fused.extend_from_slice(v);
    Ok(fused)
}

/// Permutes Q/K projection weights `[num_heads * head_dim, in_dim]` from interleaved RoPE
/// `(re_0, im_0, re_1, im_1, ...)` into split-half RoPE `(re_0..re_{d/2-1}, im_0..im_{d/2-1})`.
pub fn rope_interleaved_to_half_f32(
    w: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    if head_dim % 2 != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "rope_interleaved_to_half_f32 requires even head_dim, got {head_dim}"
        )));
    }
    let total = checked_mul3(num_heads, head_dim, in_dim, "rope_interleaved_to_half_f32")?;
    if w.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "rope_interleaved_to_half_f32 length mismatch: expected {num_heads}*{head_dim}*{in_dim}={total}, got {}",
            w.len()
        )));
    }
    let half = head_dim / 2;
    let mut dst = vec![0.0f32; total];
    for h in 0..num_heads {
        let head_row_base = h * head_dim;
        for p in 0..half {
            let src_even_start = (head_row_base + 2 * p) * in_dim;
            let src_odd_start = (head_row_base + 2 * p + 1) * in_dim;
            let dst_even_start = (head_row_base + p) * in_dim;
            let dst_odd_start = (head_row_base + half + p) * in_dim;
            dst[dst_even_start..dst_even_start + in_dim]
                .copy_from_slice(&w[src_even_start..src_even_start + in_dim]);
            dst[dst_odd_start..dst_odd_start + in_dim]
                .copy_from_slice(&w[src_odd_start..src_odd_start + in_dim]);
        }
    }
    Ok(dst)
}

/// Permutes Q/K projection weights `[num_heads * head_dim, in_dim]` from split-half RoPE
/// `(re_0..re_{d/2-1}, im_0..im_{d/2-1})` into interleaved RoPE `(re_0, im_0, re_1, im_1, ...)`.
pub fn rope_half_to_interleaved_f32(
    w: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    if head_dim % 2 != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "rope_half_to_interleaved_f32 requires even head_dim, got {head_dim}"
        )));
    }
    let total = checked_mul3(num_heads, head_dim, in_dim, "rope_half_to_interleaved_f32")?;
    if w.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "rope_half_to_interleaved_f32 length mismatch: expected {num_heads}*{head_dim}*{in_dim}={total}, got {}",
            w.len()
        )));
    }
    let half = head_dim / 2;
    let mut dst = vec![0.0f32; total];
    for h in 0..num_heads {
        let head_row_base = h * head_dim;
        for p in 0..half {
            let src_even_start = (head_row_base + p) * in_dim;
            let src_odd_start = (head_row_base + half + p) * in_dim;
            let dst_even_start = (head_row_base + 2 * p) * in_dim;
            let dst_odd_start = (head_row_base + 2 * p + 1) * in_dim;
            dst[dst_even_start..dst_even_start + in_dim]
                .copy_from_slice(&w[src_even_start..src_even_start + in_dim]);
            dst[dst_odd_start..dst_odd_start + in_dim]
                .copy_from_slice(&w[src_odd_start..src_odd_start + in_dim]);
        }
    }
    Ok(dst)
}

// ============================================================================
// Plan Synthesis & Execution
// ============================================================================

/// Builds a [`WeightRemapPlan`] translating canonical SynOP model parameters (`OutIn`, `Oihw`)
/// to `target` framework dialect naming and layout conventions.
pub fn build_remap_plan(
    model: &SynopCanonicalModel,
    target: FrameworkDialect,
) -> WeightRemapPlan {
    let synthesized_owned: Vec<ParamSpec>;
    let params: &[ParamSpec] = if model.params.is_empty() && !model.layers.is_empty() {
        let mut tmp = model.clone();
        tmp.synthesize_canonical_params();
        synthesized_owned = tmp.params;
        &synthesized_owned
    } else {
        &model.params
    };

    let mut entries = Vec::with_capacity(params.len());
    for param in params {
        let is_norm = is_norm_param(model, param);
        let is_embed = is_embedding_param(model, param);

        let (target_key, target_shape, transform) = match target {
            FrameworkDialect::SynopRust
            | FrameworkDialect::SynopPython
            | FrameworkDialect::PyTorch => {
                let transform = tied_or_identity(param);
                (param.name.clone(), param.shape.clone(), transform)
            }
            FrameworkDialect::HuggingFace => {
                let tk = format_hf_key(&param.name);
                let transform = tied_or_identity(param);
                (tk, param.shape.clone(), transform)
            }
            FrameworkDialect::JaxFlaxLinen => {
                map_flax_param(param, is_norm, is_embed, true)
            }
            FrameworkDialect::JaxFlaxNnx | FrameworkDialect::JaxPure => {
                map_flax_param(param, is_norm, is_embed, false)
            }
        };

        entries.push(WeightRemapEntry {
            source_key: param.name.clone(),
            target_key,
            source_shape: param.shape.clone(),
            target_shape,
            transform,
        });
    }

    WeightRemapPlan {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: target,
        entries,
    }
}

/// Executes all transforms in `plan` over `source_tensors`, validating shapes and verifying
/// zero non-finite (`NaN`/`Inf`) corruption across every source and target tensor.
pub fn apply_remap_plan(
    plan: &WeightRemapPlan,
    source_tensors: &BTreeMap<String, (Vec<i64>, Vec<f32>)>,
) -> TranslateResult<BTreeMap<String, (Vec<i64>, Vec<f32>)>> {
    let mut out: BTreeMap<String, (Vec<i64>, Vec<f32>)> = BTreeMap::new();

    for entry in &plan.entries {
        match &entry.transform {
            WeightTransform::Identity => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let target_shape = if entry.target_shape.is_empty() {
                    src_shape.clone()
                } else {
                    entry.target_shape.clone()
                };
                validate_shape_numel(&entry.target_key, &target_shape, src_data.len())?;
                out.insert(entry.target_key.clone(), (target_shape, src_data.clone()));
            }
            WeightTransform::Transpose2d { rows, cols } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_2d_f32(src_data, *rows, *cols)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*cols as i64, *rows as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose2d target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_oihw_to_hwio_f32(src_data, *o, *i, *kh, *kw)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*kh as i64, *kw as i64, *i as i64, *o as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose4dOihwToHwio target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::Transpose4dHwioToOihw { kh, kw, i, o } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let transposed = transpose_hwio_to_oihw_f32(src_data, *kh, *kw, *i, *o)?;
                validate_all_finite(&entry.target_key, &transposed)?;
                let target_shape = vec![*o as i64, *i as i64, *kh as i64, *kw as i64];
                if !entry.target_shape.is_empty() && entry.target_shape != target_shape {
                    return Err(TranslateError::WeightMismatch(format!(
                        "Transpose4dHwioToOihw target_shape mismatch for `{}`: plan={:?} vs computed={:?}",
                        entry.target_key, entry.target_shape, target_shape
                    )));
                }
                out.insert(entry.target_key.clone(), (target_shape, transposed));
            }
            WeightTransform::SplitFusedQkv {
                q_dim,
                k_dim,
                v_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let (q, k, v) = split_fused_qkv_f32(src_data, *q_dim, *k_dim, *v_dim, *in_dim)?;
                let (qk, kk, vk) = split_qkv_keys(&entry.target_key);
                validate_all_finite(&qk, &q)?;
                validate_all_finite(&kk, &k)?;
                validate_all_finite(&vk, &v)?;
                out.insert(qk, (vec![*q_dim as i64, *in_dim as i64], q));
                out.insert(kk, (vec![*k_dim as i64, *in_dim as i64], k));
                out.insert(vk, (vec![*v_dim as i64, *in_dim as i64], v));
            }
            WeightTransform::FuseQkv {
                q_dim,
                k_dim,
                v_dim,
                in_dim,
            } => {
                let (qk, kk, vk) = split_qkv_keys(&entry.source_key);
                let (_, q_data) = get_source_tensor(source_tensors, &qk)?;
                let (_, k_data) = get_source_tensor(source_tensors, &kk)?;
                let (_, v_data) = get_source_tensor(source_tensors, &vk)?;
                validate_all_finite(&qk, q_data)?;
                validate_all_finite(&kk, k_data)?;
                validate_all_finite(&vk, v_data)?;
                let fused = fuse_qkv_f32(q_data, k_data, v_data, *q_dim, *k_dim, *v_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &fused)?;
                let total_rows = q_dim
                    .checked_add(*k_dim)
                    .and_then(|s| s.checked_add(*v_dim))
                    .ok_or_else(|| {
                        TranslateError::InvalidArgument(
                            "FuseQkv: output rows overflow usize".to_owned(),
                        )
                    })?;
                let target_shape = vec![total_rows as i64, *in_dim as i64];
                out.insert(entry.target_key.clone(), (target_shape, fused));
            }
            WeightTransform::RopeInterleavedToHalf {
                num_heads,
                head_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let permuted =
                    rope_interleaved_to_half_f32(src_data, *num_heads, *head_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &permuted)?;
                let rows = checked_mul2(*num_heads, *head_dim, "RopeInterleavedToHalf")?;
                out.insert(
                    entry.target_key.clone(),
                    (vec![rows as i64, *in_dim as i64], permuted),
                );
            }
            WeightTransform::RopeHalfToInterleaved {
                num_heads,
                head_dim,
                in_dim,
            } => {
                let (src_shape, src_data) = get_source_tensor(source_tensors, &entry.source_key)?;
                validate_all_finite(&entry.source_key, src_data)?;
                validate_expected_shape(&entry.source_key, src_shape, &entry.source_shape)?;
                let permuted =
                    rope_half_to_interleaved_f32(src_data, *num_heads, *head_dim, *in_dim)?;
                validate_all_finite(&entry.target_key, &permuted)?;
                let rows = checked_mul2(*num_heads, *head_dim, "RopeHalfToInterleaved")?;
                out.insert(
                    entry.target_key.clone(),
                    (vec![rows as i64, *in_dim as i64], permuted),
                );
            }
            WeightTransform::TiedAlias { source_key } => {
                let (src_shape, src_data) = match source_tensors.get(source_key) {
                    Some(found) => found,
                    None => get_source_tensor(source_tensors, &entry.source_key)?,
                };
                validate_all_finite(source_key, src_data)?;
                let target_shape = if entry.target_shape.is_empty() {
                    src_shape.clone()
                } else {
                    entry.target_shape.clone()
                };
                validate_shape_numel(&entry.target_key, &target_shape, src_data.len())?;
                out.insert(entry.target_key.clone(), (target_shape, src_data.clone()));
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn tied_or_identity(param: &ParamSpec) -> WeightTransform {
    if param.role == ParamRole::TiedAlias {
        if let Some(ref src) = param.tied_to {
            return WeightTransform::TiedAlias {
                source_key: src.clone(),
            };
        }
    }
    WeightTransform::Identity
}

fn format_hf_key(canonical: &str) -> String {
    if canonical.starts_with("model.")
        || canonical == "lm_head.weight"
        || canonical == "lm_head.bias"
    {
        canonical.to_owned()
    } else {
        format!("model.{canonical}")
    }
}

fn is_norm_param(model: &SynopCanonicalModel, param: &ParamSpec) -> bool {
    if !param.name.ends_with(".weight") {
        return false;
    }
    let module_path = &param.name[..param.name.len() - ".weight".len()];
    for layer in &model.layers {
        if layer.name == module_path {
            return matches!(
                layer.kind,
                LayerKind::RmsNorm { .. }
                    | LayerKind::LayerNorm { .. }
                    | LayerKind::GroupNorm { .. }
            );
        }
    }
    let lower = module_path.to_ascii_lowercase();
    lower.ends_with("layernorm")
        || lower.ends_with("layer_norm")
        || lower.ends_with("rmsnorm")
        || lower.ends_with("rms_norm")
        || lower.ends_with("groupnorm")
        || lower.ends_with("group_norm")
        || lower == "norm"
        || lower.ends_with(".norm")
}

fn is_embedding_param(model: &SynopCanonicalModel, param: &ParamSpec) -> bool {
    if !param.name.ends_with(".weight") {
        return false;
    }
    let module_path = &param.name[..param.name.len() - ".weight".len()];
    for layer in &model.layers {
        if layer.name == module_path {
            return matches!(layer.kind, LayerKind::Embedding { .. });
        }
    }
    let lower = module_path.to_ascii_lowercase();
    lower.contains("embed") || lower == "wte" || lower.ends_with(".wte")
}

fn format_flax_key(module_path: &str, leaf: &str, linen: bool) -> String {
    if linen {
        let slash_path = module_path.replace('.', "/");
        if slash_path.is_empty() {
            format!("params/{leaf}")
        } else {
            format!("params/{slash_path}/{leaf}")
        }
    } else if module_path.is_empty() {
        leaf.to_owned()
    } else {
        format!("{module_path}.{leaf}")
    }
}

fn map_flax_param(
    param: &ParamSpec,
    is_norm: bool,
    is_embed: bool,
    linen: bool,
) -> (String, Vec<i64>, WeightTransform) {
    let (module_path, leaf) = match param.name.rsplit_once('.') {
        Some((m, l)) => (m, l),
        None => ("", param.name.as_str()),
    };

    if param.role == ParamRole::TiedAlias {
        if let Some(ref src) = param.tied_to {
            let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
            return (
                format_flax_key(module_path, target_leaf, linen),
                param.shape.clone(),
                WeightTransform::TiedAlias {
                    source_key: src.clone(),
                },
            );
        }
    }

    if is_norm && leaf == "weight" {
        return (
            format_flax_key(module_path, "scale", linen),
            param.shape.clone(),
            WeightTransform::Identity,
        );
    }

    if is_embed && leaf == "weight" {
        return (
            format_flax_key(module_path, "embedding", linen),
            param.shape.clone(),
            WeightTransform::Identity,
        );
    }

    if param.layout == TensorLayout::OutIn
        && param.shape.len() == 2
        && param.shape[0] >= 0
        && param.shape[1] >= 0
    {
        let rows = param.shape[0] as usize;
        let cols = param.shape[1] as usize;
        let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
        return (
            format_flax_key(module_path, target_leaf, linen),
            vec![cols as i64, rows as i64],
            WeightTransform::Transpose2d { rows, cols },
        );
    }

    if param.layout == TensorLayout::Oihw
        && param.shape.len() == 4
        && param.shape[0] >= 0
        && param.shape[1] >= 0
        && param.shape[2] >= 0
        && param.shape[3] >= 0
    {
        let o = param.shape[0] as usize;
        let i = param.shape[1] as usize;
        let kh = param.shape[2] as usize;
        let kw = param.shape[3] as usize;
        let target_leaf = if leaf == "weight" { "kernel" } else { leaf };
        return (
            format_flax_key(module_path, target_leaf, linen),
            vec![kh as i64, kw as i64, i as i64, o as i64],
            WeightTransform::Transpose4dOihwToHwio { o, i, kh, kw },
        );
    }

    (
        format_flax_key(module_path, leaf, linen),
        param.shape.clone(),
        WeightTransform::Identity,
    )
}

fn split_qkv_keys(spec: &str) -> (String, String, String) {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() == 3 && !parts[0].is_empty() && !parts[1].is_empty() && !parts[2].is_empty() {
        return (
            parts[0].to_owned(),
            parts[1].to_owned(),
            parts[2].to_owned(),
        );
    }
    (format!("{spec}.q"), format!("{spec}.k"), format!("{spec}.v"))
}

fn get_source_tensor<'a>(
    map: &'a BTreeMap<String, (Vec<i64>, Vec<f32>)>,
    key: &str,
) -> TranslateResult<&'a (Vec<i64>, Vec<f32>)> {
    map.get(key).ok_or_else(|| {
        TranslateError::WeightMismatch(format!("missing source tensor `{key}` in remap input"))
    })
}

fn validate_all_finite(key: &str, data: &[f32]) -> TranslateResult<()> {
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(TranslateError::WeightMismatch(format!(
                "non-finite value ({v}) detected in tensor `{key}` at flat index {idx}"
            )));
        }
    }
    Ok(())
}

fn validate_expected_shape(key: &str, actual: &[i64], expected: &[i64]) -> TranslateResult<()> {
    if !expected.is_empty() && actual != expected {
        return Err(TranslateError::WeightMismatch(format!(
            "shape mismatch for tensor `{key}`: expected {expected:?}, got {actual:?}"
        )));
    }
    Ok(())
}

fn validate_shape_numel(key: &str, shape: &[i64], len: usize) -> TranslateResult<()> {
    let mut prod = 1usize;
    for &d in shape {
        if d < 0 {
            return Err(TranslateError::InvalidArgument(format!(
                "negative dimension {d} in concrete tensor shape for `{key}`"
            )));
        }
        prod = prod.checked_mul(d as usize).ok_or_else(|| {
            TranslateError::InvalidArgument(format!(
                "shape product overflows usize for tensor `{key}`"
            ))
        })?;
    }
    if prod != len {
        return Err(TranslateError::WeightMismatch(format!(
            "tensor `{key}` numel mismatch: shape {shape:?} expects {prod} elements, got {len}"
        )));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CanonicalDType;

    #[test]
    fn test_transpose_2d_exact_roundtrip_and_linear_equivalence() {
        let rows = 5usize; // out_features
        let cols = 7usize; // in_features
        let w_pt: Vec<f32> = (0..(rows * cols))
            .map(|idx| (idx as f32) * 0.125 - 1.5)
            .collect();

        let w_flax = transpose_2d_f32(&w_pt, rows, cols).expect("2d transpose failed");
        let w_back = transpose_2d_f32(&w_flax, cols, rows).expect("2d inverse transpose failed");
        assert_eq!(w_pt, w_back);

        // Verify x @ W_pt^T == x @ W_flax across batch = 3
        let batch = 3usize;
        let x: Vec<f32> = (0..(batch * cols))
            .map(|idx| ((idx as f32) * 0.37).sin())
            .collect();

        for b in 0..batch {
            for o in 0..rows {
                let mut y_pt = 0.0f64;
                let mut y_flax = 0.0f64;
                for i in 0..cols {
                    let xv = x[b * cols + i] as f64;
                    y_pt += xv * (w_pt[o * cols + i] as f64);
                    y_flax += xv * (w_flax[i * rows + o] as f64);
                }
                assert_eq!(y_pt.to_bits(), y_flax.to_bits());
            }
        }
    }

    #[test]
    fn test_transpose_4d_oihw_hwio_roundtrip() {
        let (o, i, kh, kw) = (4, 3, 5, 2);
        let src: Vec<f32> = (0..(o * i * kh * kw)).map(|v| v as f32 * 0.5).collect();
        let hwio = transpose_oihw_to_hwio_f32(&src, o, i, kh, kw).expect("oihw->hwio");
        assert_eq!(hwio.len(), src.len());
        // Spot-check exact element placement: src[oo, ii, h, w] == hwio[h, w, ii, oo]
        for oo in 0..o {
            for ii in 0..i {
                for h in 0..kh {
                    for w in 0..kw {
                        let s = src[((oo * i + ii) * kh + h) * kw + w];
                        let d = hwio[((h * kw + w) * i + ii) * o + oo];
                        assert_eq!(s.to_bits(), d.to_bits());
                    }
                }
            }
        }
        let back = transpose_hwio_to_oihw_f32(&hwio, kh, kw, i, o).expect("hwio->oihw");
        assert_eq!(src, back);
    }

    #[test]
    fn test_qkv_split_and_fuse_roundtrip() {
        let (q_dim, k_dim, v_dim, in_dim) = (8, 4, 4, 6);
        let q: Vec<f32> = (0..(q_dim * in_dim)).map(|v| 1.0 + v as f32).collect();
        let k: Vec<f32> = (0..(k_dim * in_dim)).map(|v| 100.0 + v as f32).collect();
        let v: Vec<f32> = (0..(v_dim * in_dim)).map(|v| 200.0 + v as f32).collect();

        let fused = fuse_qkv_f32(&q, &k, &v, q_dim, k_dim, v_dim, in_dim).expect("fuse");
        assert_eq!(fused.len(), (q_dim + k_dim + v_dim) * in_dim);

        let (q2, k2, v2) =
            split_fused_qkv_f32(&fused, q_dim, k_dim, v_dim, in_dim).expect("split");
        assert_eq!(q, q2);
        assert_eq!(k, k2);
        assert_eq!(v, v2);
    }

    #[test]
    fn test_rope_interleaved_half_roundtrip_and_odd_head_dim_rejected() {
        let (num_heads, head_dim, in_dim) = (3, 6, 4);
        let w: Vec<f32> = (0..(num_heads * head_dim * in_dim))
            .map(|v| v as f32)
            .collect();

        let half = rope_interleaved_to_half_f32(&w, num_heads, head_dim, in_dim)
            .expect("interleaved->half");
        // Head 0: interleaved rows [0, 1, 2, 3, 4, 5] -> half rows [0, 2, 4, 1, 3, 5]
        for c in 0..in_dim {
            assert_eq!(half[0 * in_dim + c], w[0 * in_dim + c]);
            assert_eq!(half[1 * in_dim + c], w[2 * in_dim + c]);
            assert_eq!(half[2 * in_dim + c], w[4 * in_dim + c]);
            assert_eq!(half[3 * in_dim + c], w[1 * in_dim + c]);
            assert_eq!(half[4 * in_dim + c], w[3 * in_dim + c]);
            assert_eq!(half[5 * in_dim + c], w[5 * in_dim + c]);
        }

        let back = rope_half_to_interleaved_f32(&half, num_heads, head_dim, in_dim)
            .expect("half->interleaved");
        assert_eq!(w, back);

        assert!(rope_interleaved_to_half_f32(&[0.0; 12], 1, 3, 4).is_err());
        assert!(rope_half_to_interleaved_f32(&[0.0; 12], 1, 3, 4).is_err());
    }

    #[test]
    fn test_overflow_and_length_mismatch_guards() {
        assert!(transpose_2d_f32(&[1.0; 5], 2, 3).is_err());
        assert!(transpose_2d_f32(&[], usize::MAX, 2).is_err());
        assert!(transpose_oihw_to_hwio_f32(&[1.0; 7], 2, 2, 2, 2).is_err());
        assert!(split_fused_qkv_f32(&[1.0; 3], 2, 2, 2, 2).is_err());
        assert!(fuse_qkv_f32(&[1.0; 2], &[1.0; 2], &[1.0; 2], 2, 2, 2, 2).is_err());
    }

    fn build_mixed_model() -> SynopCanonicalModel {
        let mut m = SynopCanonicalModel::new("TinyMixed", FrameworkDialect::PyTorch, "hybrid");
        m.metadata
            .insert("tie_word_embeddings".to_owned(), "true".to_owned());
        m.add_input("x", vec![-1, 4], CanonicalDType::F32);
        m.add_layer(
            "embed_tokens",
            LayerKind::Embedding {
                vocab_size: 8,
                embed_dim: 4,
            },
        );
        m.add_layer(
            "conv1",
            LayerKind::Conv2d {
                in_channels: 2,
                out_channels: 3,
                kernel_h: 2,
                kernel_w: 2,
                stride_h: 1,
                stride_w: 1,
                pad_h: 0,
                pad_w: 0,
                bias: true,
            },
        );
        m.add_layer("norm", LayerKind::RmsNorm { dim: 4, eps: 1e-6 });
        m.add_layer(
            "proj",
            LayerKind::Linear {
                in_features: 4,
                out_features: 6,
                bias: true,
            },
        );
        m.add_layer(
            "lm_head",
            LayerKind::Linear {
                in_features: 4,
                out_features: 8,
                bias: false,
            },
        );
        m.synthesize_canonical_params();
        m
    }

    #[test]
    fn test_flax_linen_and_nnx_remap_plan_apply_and_linear_equivalence() {
        let m = build_mixed_model();
        let linen_plan = build_remap_plan(&m, FrameworkDialect::JaxFlaxLinen);
        let nnx_plan = build_remap_plan(&m, FrameworkDialect::JaxFlaxNnx);
        let hf_plan = build_remap_plan(&m, FrameworkDialect::HuggingFace);

        // Verify key naming rules
        assert!(linen_plan
            .entries
            .iter()
            .any(|e| e.source_key == "embed_tokens.weight"
                && e.target_key == "params/embed_tokens/embedding"));
        assert!(linen_plan
            .entries
            .iter()
            .any(|e| e.source_key == "norm.weight" && e.target_key == "params/norm/scale"));
        assert!(linen_plan.entries.iter().any(|e| e.source_key == "proj.weight"
            && e.target_key == "params/proj/kernel"
            && e.target_shape == vec![4, 6]
            && matches!(e.transform, WeightTransform::Transpose2d { rows: 6, cols: 4 })));
        assert!(linen_plan.entries.iter().any(|e| e.source_key == "conv1.weight"
            && e.target_key == "params/conv1/kernel"
            && e.target_shape == vec![2, 2, 2, 3]
            && matches!(
                e.transform,
                WeightTransform::Transpose4dOihwToHwio {
                    o: 3,
                    i: 2,
                    kh: 2,
                    kw: 2
                }
            )));
        assert!(nnx_plan
            .entries
            .iter()
            .any(|e| e.source_key == "proj.weight" && e.target_key == "proj.kernel"));
        assert!(nnx_plan
            .entries
            .iter()
            .any(|e| e.source_key == "norm.weight" && e.target_key == "norm.scale"));
        assert!(hf_plan
            .entries
            .iter()
            .any(|e| e.source_key == "embed_tokens.weight"
                && e.target_key == "model.embed_tokens.weight"));
        assert!(hf_plan
            .entries
            .iter()
            .any(|e| e.source_key == "lm_head.weight" && e.target_key == "lm_head.weight"));

        // Populate concrete canonical weights
        let mut src_tensors = BTreeMap::new();
        for (idx, p) in m.params.iter().enumerate() {
            let numel: usize = p.shape.iter().map(|&d| d as usize).product();
            let data: Vec<f32> = (0..numel)
                .map(|j| ((idx * 31 + j) as f32) * 0.05 - 0.5)
                .collect();
            src_tensors.insert(p.name.clone(), (p.shape.clone(), data));
        }

        let linen_out = apply_remap_plan(&linen_plan, &src_tensors).expect("apply linen");
        let nnx_out = apply_remap_plan(&nnx_plan, &src_tensors).expect("apply nnx");

        // Verify tied alias copied embed_tokens.weight verbatim
        let (_, emb_data) = &src_tensors["embed_tokens.weight"];
        assert_eq!(&linen_out["params/lm_head/kernel"].1, emb_data);

        // Verify x @ W_pt^T == x @ W_flax for both Linen and NNX
        let (_, w_pt) = &src_tensors["proj.weight"];
        let (linen_shape, w_linen) = &linen_out["params/proj/kernel"];
        let (nnx_shape, w_nnx) = &nnx_out["proj.kernel"];
        assert_eq!(linen_shape, &vec![4, 6]);
        assert_eq!(nnx_shape, &vec![4, 6]);
        assert_eq!(w_linen, w_nnx);

        let x = [0.25f32, -0.5, 1.25, 0.75];
        for o in 0..6 {
            let mut y_pt = 0.0f64;
            let mut y_flax = 0.0f64;
            for i in 0..4 {
                y_pt += (x[i] as f64) * (w_pt[o * 4 + i] as f64);
                y_flax += (x[i] as f64) * (w_linen[i * 6 + o] as f64);
            }
            assert_eq!(y_pt.to_bits(), y_flax.to_bits());
        }

        // Verify JSON & Python script emission contain valid structure
        let json = linen_plan.to_json();
        assert!(json.contains("\"target_dialect\":\"jax_flax_linen\""));
        assert!(json.contains("\"transpose_2d\""));
        assert!(json.contains("\"transpose_4d_oihw_to_hwio\""));

        let py = linen_plan.to_python_script();
        assert!(py.contains("from safetensors.numpy import load_file, save_file"));
        assert!(py.contains("params/proj/kernel"));
        assert!(py.contains("np.transpose("));

        // Verify non-finite corruption is rejected cleanly
        let mut bad = src_tensors.clone();
        if let Some((_, ref mut vals)) = bad.get_mut("proj.weight") {
            vals[0] = f32::NAN;
        }
        assert!(apply_remap_plan(&linen_plan, &bad).is_err());
    }

    #[test]
    fn test_apply_remap_plan_all_advanced_transforms() {
        let mut src = BTreeMap::new();
        // Fused QKV: (q=4, k=2, v=2) x in=3 => [8, 3]
        let fused_qkv: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 + 1.0).collect();
        src.insert("attn.qkv.weight".to_owned(), (vec![8, 3], fused_qkv.clone()));

        // Interleaved RoPE Q: num_heads=2, head_dim=4, in_dim=3 => [8, 3]
        let rope_inter: Vec<f32> = (0..24).map(|i| (i as f32) - 5.0).collect();
        src.insert("attn.q.weight".to_owned(), (vec![8, 3], rope_inter.clone()));

        // HWIO Conv2d: kh=2, kw=2, i=2, o=3 => [2, 2, 2, 3]
        let hwio: Vec<f32> = (0..24).map(|i| (i as f32) * 0.1).collect();
        src.insert("conv.kernel".to_owned(), (vec![2, 2, 2, 3], hwio.clone()));

        let plan_fwd = WeightRemapPlan {
            model_name: "AdvancedTransforms".to_owned(),
            source_dialect: FrameworkDialect::PyTorch,
            target_dialect: FrameworkDialect::HuggingFace,
            entries: vec![
                WeightRemapEntry {
                    source_key: "attn.qkv.weight".to_owned(),
                    target_key: "attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight"
                        .to_owned(),
                    source_shape: vec![8, 3],
                    target_shape: vec![8, 3],
                    transform: WeightTransform::SplitFusedQkv {
                        q_dim: 4,
                        k_dim: 2,
                        v_dim: 2,
                        in_dim: 3,
                    },
                },
                WeightRemapEntry {
                    source_key: "attn.q.weight".to_owned(),
                    target_key: "attn.q_half.weight".to_owned(),
                    source_shape: vec![8, 3],
                    target_shape: vec![8, 3],
                    transform: WeightTransform::RopeInterleavedToHalf {
                        num_heads: 2,
                        head_dim: 4,
                        in_dim: 3,
                    },
                },
                WeightRemapEntry {
                    source_key: "conv.kernel".to_owned(),
                    target_key: "conv.weight".to_owned(),
                    source_shape: vec![2, 2, 2, 3],
                    target_shape: vec![3, 2, 2, 2],
                    transform: WeightTransform::Transpose4dHwioToOihw {
                        kh: 2,
                        kw: 2,
                        i: 2,
                        o: 3,
                    },
                },
            ],
        };

        let mid = apply_remap_plan(&plan_fwd, &src).expect("forward advanced remap");
        assert_eq!(mid["attn.q_proj.weight"].0, vec![4, 3]);
        assert_eq!(mid["attn.k_proj.weight"].0, vec![2, 3]);
        assert_eq!(mid["attn.v_proj.weight"].0, vec![2, 3]);
        assert_eq!(mid["conv.weight"].0, vec![3, 2, 2, 2]);

        let plan_inv = WeightRemapPlan {
            model_name: "AdvancedTransformsInv".to_owned(),
            source_dialect: FrameworkDialect::HuggingFace,
            target_dialect: FrameworkDialect::PyTorch,
            entries: vec![
                WeightRemapEntry {
                    source_key: "attn.q_proj.weight,attn.k_proj.weight,attn.v_proj.weight"
                        .to_owned(),
                    target_key: "attn.qkv.weight".to_owned(),
                    source_shape: vec![8, 3],
                    target_shape: vec![8, 3],
                    transform: WeightTransform::FuseQkv {
                        q_dim: 4,
                        k_dim: 2,
                        v_dim: 2,
                        in_dim: 3,
                    },
                },
                WeightRemapEntry {
                    source_key: "attn.q_half.weight".to_owned(),
                    target_key: "attn.q.weight".to_owned(),
                    source_shape: vec![8, 3],
                    target_shape: vec![8, 3],
                    transform: WeightTransform::RopeHalfToInterleaved {
                        num_heads: 2,
                        head_dim: 4,
                        in_dim: 3,
                    },
                },
                WeightRemapEntry {
                    source_key: "conv.weight".to_owned(),
                    target_key: "conv.kernel".to_owned(),
                    source_shape: vec![3, 2, 2, 2],
                    target_shape: vec![2, 2, 2, 3],
                    transform: WeightTransform::Transpose4dOihwToHwio {
                        o: 3,
                        i: 2,
                        kh: 2,
                        kw: 2,
                    },
                },
            ],
        };

        let back = apply_remap_plan(&plan_inv, &mid).expect("inverse advanced remap");
        assert_eq!(back["attn.qkv.weight"].1, fused_qkv);
        assert_eq!(back["attn.q.weight"].1, rope_inter);
        assert_eq!(back["conv.kernel"].1, hwio);

        let py_fwd = plan_fwd.to_python_script();
        assert!(py_fwd.contains("_rope_interleaved_to_half"));
        let py_inv = plan_inv.to_python_script();
        assert!(py_inv.contains("np.concatenate("));
        assert!(py_inv.contains("_rope_half_to_interleaved"));
    }
}
