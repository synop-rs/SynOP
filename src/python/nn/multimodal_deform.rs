//! PyO3 bindings for `synop-nn` deformable attention, 3D video patchify/deconv,
//! diffusion timestep/CFG helpers, and AlphaFold2 FAPE loss.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_nn::{
    ConvTranspose3d, MSDeformAttnConfig, MultiScaleDeformableAttention, PatchEmbed3d, Rigid3D,
    SinusoidalTimestepEmbed, SplitMix64, Unpatchify3d, cfg_combine as rust_cfg_combine,
    fape_loss as rust_fape_loss,
};

use crate::python::{PyTensor, cpu_ctx};

use super::compute_err;

#[pyclass(name = "MultiScaleDeformableAttention")]
pub struct PyMultiScaleDeformableAttention {
    inner: MultiScaleDeformableAttention,
}

#[pymethods]
impl PyMultiScaleDeformableAttention {
    #[new]
    #[pyo3(signature = (d_model, n_levels, n_heads, n_points, seed=42))]
    fn new(
        d_model: usize,
        n_levels: usize,
        n_heads: usize,
        n_points: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = MSDeformAttnConfig { d_model, n_levels, n_heads, n_points };
        Ok(Self {
            inner: MultiScaleDeformableAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward(
        &self,
        query: &PyTensor,
        reference_points: &PyTensor,
        input_flatten: &PyTensor,
        spatial_shapes: Vec<(usize, usize)>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward(&ctx, &query.inner, &reference_points.inner, &input_flatten.inner, &spatial_shapes)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "ConvTranspose3d")]
pub struct PyConvTranspose3d {
    inner: ConvTranspose3d,
}

#[pymethods]
impl PyConvTranspose3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=(1, 1, 1), padding=(0, 0, 0), output_padding=(0, 0, 0), bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        output_padding: (usize, usize, usize),
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvTranspose3d::new(
                &ctx,
                in_channels,
                out_channels,
                [kernel_size.0, kernel_size.1, kernel_size.2],
                [stride.0, stride.1, stride.2],
                [padding.0, padding.1, padding.2],
                [output_padding.0, output_padding.1, output_padding.2],
                bias,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "PatchEmbed3d")]
pub struct PyPatchEmbed3d {
    inner: PatchEmbed3d,
}

#[pymethods]
impl PyPatchEmbed3d {
    #[new]
    #[pyo3(signature = (in_channels, d_model, patch_size=(2, 4, 4), seed=42))]
    fn new(
        in_channels: usize,
        d_model: usize,
        patch_size: (usize, usize, usize),
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: PatchEmbed3d::new(
                &ctx,
                in_channels,
                d_model,
                [patch_size.0, patch_size.1, patch_size.2],
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[allow(clippy::type_complexity)]
    fn forward(&self, x: &PyTensor) -> PyResult<(PyTensor, Vec<(usize, usize, usize)>)> {
        let ctx = cpu_ctx()?;
        let (tokens, coords) = self.inner.forward(&ctx, &x.inner).map_err(compute_err)?;
        let py_coords = coords.into_iter().map(|c| (c[0], c[1], c[2])).collect();
        Ok((PyTensor { inner: tokens }, py_coords))
    }
}

#[pyclass(name = "Unpatchify3d")]
pub struct PyUnpatchify3d {
    inner: Unpatchify3d,
}

#[pymethods]
impl PyUnpatchify3d {
    #[new]
    #[pyo3(signature = (d_model, out_channels, patch_size=(2, 4, 4), seed=42))]
    fn new(
        d_model: usize,
        out_channels: usize,
        patch_size: (usize, usize, usize),
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Unpatchify3d::new(
                &ctx,
                d_model,
                out_channels,
                [patch_size.0, patch_size.1, patch_size.2],
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    fn forward(&self, tokens: &PyTensor, grid: (usize, usize, usize)) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward(&ctx, &tokens.inner, [grid.0, grid.1, grid.2])
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "SinusoidalTimestepEmbed")]
pub struct PySinusoidalTimestepEmbed {
    inner: SinusoidalTimestepEmbed,
}

#[pymethods]
impl PySinusoidalTimestepEmbed {
    #[new]
    #[pyo3(signature = (freq_dim, d_out, seed=42))]
    fn new(freq_dim: usize, d_out: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SinusoidalTimestepEmbed::new(&ctx, freq_dim, d_out, &mut rng)
                .map_err(compute_err)?,
        })
    }

    fn forward(&self, timesteps: Vec<f32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &timesteps).map_err(compute_err)?,
        })
    }
}

#[pyfunction]
pub(super) fn cfg_combine(
    uncond: &PyTensor,
    cond: &PyTensor,
    guidance_scale: f32,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: rust_cfg_combine(&ctx, &uncond.inner, &cond.inner, guidance_scale)
            .map_err(compute_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (pred_rot, pred_trans, true_rot, true_trans, pred_points, true_points, clamp_dist=10.0, length_scale=10.0, eps=1e-8))]
#[allow(clippy::too_many_arguments)]
pub(super) fn fape_loss(
    pred_rot: Vec<[f32; 9]>,
    pred_trans: Vec<[f32; 3]>,
    true_rot: Vec<[f32; 9]>,
    true_trans: Vec<[f32; 3]>,
    pred_points: Vec<[f32; 3]>,
    true_points: Vec<[f32; 3]>,
    clamp_dist: f32,
    length_scale: f32,
    eps: f32,
) -> PyResult<f32> {
    if pred_rot.len() != pred_trans.len() || true_rot.len() != true_trans.len() {
        return Err(PyValueError::new_err(
            "fape_loss: rot and trans lengths must match",
        ));
    }
    let pred_frames = Rigid3D { rot: pred_rot, trans: pred_trans };
    let true_frames = Rigid3D { rot: true_rot, trans: true_trans };
    rust_fape_loss(
        &pred_frames,
        &true_frames,
        &pred_points,
        &true_points,
        clamp_dist,
        length_scale,
        eps,
    )
    .map_err(compute_err)
}
