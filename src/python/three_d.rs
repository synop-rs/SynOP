//! Layer 3 (`synop-3d`) PyO3 bindings exposed as `synop._core.three_d`:
//! - 3D Gaussian Splatting (3DGS): `CameraIntrinsics`, `ProjectedSplatSet`,
//!   `GaussianSplat3dScene`, `gaussian_3d_project_splats`, `gaussian_splat_rasterize_fwd`,
//!   `gaussian_splat_rasterize_bwd`
//! - Instant-NGP Multi-Resolution HashGrid & NeRF: `HashGridConfig`, `InstantNgpNerfModel`,
//!   `hash_grid_encode_fwd`, `hash_grid_encode_bwd`, `nerf_volume_render_fwd`, `nerf_volume_render_bwd`
//! - 3D Point Clouds: `PointNet2SetAbstraction`

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_3d::ops::{
    gaussian_splat_rasterize_bwd_tensor as rust_gs_bwd_tensor,
    nerf_volume_render_fwd_tensor as rust_nerf_fwd_tensor,
};
use synop_3d::{
    gaussian_3d_project_splats as rust_project_splats,
    gaussian_splat_rasterize_fwd as rust_gs_fwd, hash_grid_encode_bwd as rust_hash_bwd,
    hash_grid_encode_fwd as rust_hash_fwd, nerf_volume_render_bwd as rust_nerf_bwd,
    CameraIntrinsics, GaussianSplat3dScene, HashGridConfig, InstantNgpNerfModel,
    PointNet2SetAbstraction, ProjectedSplatSet,
};
use synop_compute::ComputeError;
use synop_nn::SplitMix64;

use super::{cpu_ctx, PyTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

#[pyclass(name = "CameraIntrinsics", frozen)]
#[derive(Clone, Copy)]
pub struct PyCameraIntrinsics {
    inner: CameraIntrinsics,
}

#[pymethods]
impl PyCameraIntrinsics {
    #[staticmethod]
    fn identity(width: usize, height: usize, focal: f32) -> Self {
        Self { inner: CameraIntrinsics::identity(width, height, focal) }
    }
    #[getter]
    fn width(&self) -> usize { self.inner.width }
    #[getter]
    fn height(&self) -> usize { self.inner.height }
    #[getter]
    fn fx(&self) -> f32 { self.inner.fx }
    #[getter]
    fn fy(&self) -> f32 { self.inner.fy }
}

#[pyclass(name = "ProjectedSplatSet", frozen)]
#[derive(Clone)]
pub struct PyProjectedSplatSet {
    inner: ProjectedSplatSet,
}

#[pymethods]
impl PyProjectedSplatSet {
    #[getter]
    fn count(&self) -> usize { self.inner.indices.len() }
    #[getter]
    fn indices(&self) -> Vec<usize> { self.inner.indices.clone() }
    #[getter]
    fn means2d(&self) -> Vec<f32> { self.inner.means2d.clone() }
    #[getter]
    fn conics(&self) -> Vec<f32> { self.inner.conics.clone() }
    #[getter]
    fn colors(&self) -> Vec<f32> { self.inner.colors.clone() }
    #[getter]
    fn opacities(&self) -> Vec<f32> { self.inner.opacities.clone() }
    #[getter]
    fn depths(&self) -> Vec<f32> { self.inner.depths.clone() }
}

#[pyfunction]
fn gaussian_3d_project_splats(
    means3d: Vec<f32>,
    log_scales: Vec<f32>,
    quats_wxyz: Vec<f32>,
    sh_dc: Vec<f32>,
    opacity_logits: Vec<f32>,
    cam: &PyCameraIntrinsics,
) -> PyResult<PyProjectedSplatSet> {
    let n = opacity_logits.len();
    if means3d.len() != n * 3
        || log_scales.len() != n * 3
        || quats_wxyz.len() != n * 4
        || sh_dc.len() != n * 3
    {
        return Err(PyValueError::new_err(
            "gaussian_3d_project_splats: input slice length mismatch",
        ));
    }
    let set = rust_project_splats(
        &means3d, &log_scales, &quats_wxyz, &sh_dc, &opacity_logits, &cam.inner,
    );
    Ok(PyProjectedSplatSet { inner: set })
}

#[pyfunction]
#[pyo3(signature = (means2d, conics, colors, opacities, height, width, bg_rgb=[0.0, 0.0, 0.0]))]
fn gaussian_splat_rasterize_fwd(
    means2d: &PyTensor,
    conics: &PyTensor,
    colors: &PyTensor,
    opacities: &PyTensor,
    height: usize,
    width: usize,
    bg_rgb: [f32; 3],
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (img, tr) = rust_gs_fwd(
        &ctx, &means2d.inner, &conics.inner, &colors.inner, &opacities.inner, bg_rgb, height, width,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: img }, PyTensor { inner: tr }))
}

#[pyfunction]
#[pyo3(signature = (d_img, means2d, conics, colors, opacities, height, width, bg_rgb=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
fn gaussian_splat_rasterize_bwd(
    d_img: &PyTensor,
    means2d: &PyTensor,
    conics: &PyTensor,
    colors: &PyTensor,
    opacities: &PyTensor,
    height: usize,
    width: usize,
    bg_rgb: [f32; 3],
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dm, dc, dcol, dop) = rust_gs_bwd_tensor(
        &ctx, &d_img.inner, &means2d.inner, &conics.inner, &colors.inner, &opacities.inner, bg_rgb,
        height, width,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: dm },
        PyTensor { inner: dc },
        PyTensor { inner: dcol },
        PyTensor { inner: dop },
    ))
}

#[pyclass(name = "GaussianSplat3dScene")]
pub struct PyGaussianSplat3dScene {
    inner: GaussianSplat3dScene,
}

#[pymethods]
impl PyGaussianSplat3dScene {
    #[new]
    #[pyo3(signature = (num_gaussians, seed=42))]
    fn new(num_gaussians: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GaussianSplat3dScene::new(&ctx, num_gaussians, &mut rng).map_err(compute_err)?,
        })
    }

    #[getter]
    fn num_gaussians(&self) -> usize { self.inner.num_gaussians }

    #[pyo3(signature = (cam, bg_rgb=[0.0, 0.0, 0.0]))]
    fn render_camera(
        &self,
        cam: &PyCameraIntrinsics,
        bg_rgb: [f32; 3],
    ) -> PyResult<(PyTensor, PyTensor, PyProjectedSplatSet)> {
        let ctx = cpu_ctx()?;
        let (img, tr, proj) = self
            .inner
            .render_camera(&ctx, &cam.inner, bg_rgb)
            .map_err(compute_err)?;
        Ok((
            PyTensor { inner: img },
            PyTensor { inner: tr },
            PyProjectedSplatSet { inner: proj },
        ))
    }

    #[pyo3(signature = (grad_norms, grad_threshold=0.05, min_opacity=0.01))]
    fn densify_and_prune(
        &mut self,
        grad_norms: Vec<f32>,
        grad_threshold: f32,
        min_opacity: f32,
    ) -> PyResult<(usize, usize)> {
        let ctx = cpu_ctx()?;
        self.inner
            .densify_and_prune(&ctx, &grad_norms, grad_threshold, min_opacity)
            .map_err(compute_err)
    }
}

#[pyclass(name = "HashGridConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyHashGridConfig {
    inner: HashGridConfig,
}

#[pymethods]
impl PyHashGridConfig {
    #[new]
    #[pyo3(signature = (num_levels=8, table_size=4096, feat_dim=2, base_resolution=8, per_level_scale=1.5))]
    fn new(
        num_levels: usize,
        table_size: usize,
        feat_dim: usize,
        base_resolution: u32,
        per_level_scale: f32,
    ) -> Self {
        Self {
            inner: HashGridConfig {
                num_levels, table_size, feat_dim, base_resolution, per_level_scale,
            },
        }
    }
    #[getter]
    fn num_levels(&self) -> usize { self.inner.num_levels }
    #[getter]
    fn table_size(&self) -> usize { self.inner.table_size }
    #[getter]
    fn feat_dim(&self) -> usize { self.inner.feat_dim }
    #[getter]
    fn out_dim(&self) -> usize { self.inner.out_dim() }
    fn level_resolutions(&self) -> Vec<u32> { self.inner.level_resolutions() }
}

#[pyfunction]
fn hash_grid_encode_fwd(
    coords: &PyTensor,
    table: &PyTensor,
    cfg: &PyHashGridConfig,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_hash_fwd(&ctx, &coords.inner, &table.inner, cfg.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
fn hash_grid_encode_bwd(
    coords: &PyTensor,
    d_out: &PyTensor,
    cfg: &PyHashGridConfig,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_hash_bwd(&ctx, &coords.inner, &d_out.inner, cfg.inner).map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (sigmas, rgbs, deltas, z_vals, n_rays, n_samples, bg_rgb=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
fn nerf_volume_render_fwd(
    sigmas: &PyTensor,
    rgbs: &PyTensor,
    deltas: &PyTensor,
    z_vals: &PyTensor,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (rgb, depth, acc, weights) = rust_nerf_fwd_tensor(
        &ctx, &sigmas.inner, &rgbs.inner, &deltas.inner, &z_vals.inner, n_rays, n_samples, bg_rgb,
    )
    .map_err(compute_err)?;
    Ok((
        PyTensor { inner: rgb },
        PyTensor { inner: depth },
        PyTensor { inner: acc },
        PyTensor { inner: weights },
    ))
}

#[pyfunction]
#[pyo3(signature = (d_rgb, sigmas, rgbs, deltas, n_rays, n_samples, bg_rgb=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
fn nerf_volume_render_bwd(
    d_rgb: Vec<f32>,
    sigmas: Vec<f32>,
    rgbs: Vec<f32>,
    deltas: Vec<f32>,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> (Vec<f32>, Vec<f32>) {
    rust_nerf_bwd(&d_rgb, &sigmas, &rgbs, &deltas, n_rays, n_samples, bg_rgb)
}

#[pyclass(name = "InstantNgpNerfModel")]
pub struct PyInstantNgpNerfModel {
    inner: InstantNgpNerfModel,
}

#[pymethods]
impl PyInstantNgpNerfModel {
    #[new]
    #[pyo3(signature = (cfg, hidden_dim=32, seed=42))]
    fn new(cfg: &PyHashGridConfig, hidden_dim: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: InstantNgpNerfModel::new(&ctx, cfg.inner, hidden_dim, &mut rng)
                .map_err(compute_err)?,
        })
    }

    fn query_points(&self, coords: &PyTensor) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        self.inner.query_points(&ctx, &coords.inner).map_err(compute_err)
    }

    #[pyo3(signature = (coords, deltas, z_vals, n_rays, n_samples, bg_rgb=[0.0, 0.0, 0.0]))]
    #[allow(clippy::too_many_arguments)]
    fn render_rays(
        &self,
        coords: &PyTensor,
        deltas: Vec<f32>,
        z_vals: Vec<f32>,
        n_rays: usize,
        n_samples: usize,
        bg_rgb: [f32; 3],
    ) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (rgb, depth, acc) = self
            .inner
            .render_rays(&ctx, &coords.inner, &deltas, &z_vals, n_rays, n_samples, bg_rgb)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: rgb }, PyTensor { inner: depth }, PyTensor { inner: acc }))
    }
}

#[pyclass(name = "PointNet2SetAbstraction")]
pub struct PyPointNet2SetAbstraction {
    inner: PointNet2SetAbstraction,
}

#[pymethods]
impl PyPointNet2SetAbstraction {
    #[new]
    #[pyo3(signature = (num_centroids, radius, max_samples, coord_dim, in_feat_dim, hidden_dim, out_dim, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_centroids: usize,
        radius: f32,
        max_samples: usize,
        coord_dim: usize,
        in_feat_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: PointNet2SetAbstraction::new(
                &ctx, num_centroids, radius, max_samples, coord_dim, in_feat_dim, hidden_dim,
                out_dim, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (coords, features=None))]
    fn forward(
        &self,
        coords: &PyTensor,
        features: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, PyTensor, Vec<usize>)> {
        let ctx = cpu_ctx()?;
        let (cc, pf, idx) = self
            .inner
            .forward_infer(&ctx, &coords.inner, features.map(|f| &f.inner))
            .map_err(compute_err)?;
        Ok((PyTensor { inner: cc }, PyTensor { inner: pf }, idx))
    }
}

pub fn register_three_d_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "three_d")?;
    m.add_class::<PyCameraIntrinsics>()?;
    m.add_class::<PyProjectedSplatSet>()?;
    m.add_class::<PyGaussianSplat3dScene>()?;
    m.add_class::<PyHashGridConfig>()?;
    m.add_class::<PyInstantNgpNerfModel>()?;
    m.add_class::<PyPointNet2SetAbstraction>()?;
    m.add_function(wrap_pyfunction!(gaussian_3d_project_splats, &m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_splat_rasterize_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_splat_rasterize_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(hash_grid_encode_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(hash_grid_encode_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(nerf_volume_render_fwd, &m)?)?;
    m.add_function(wrap_pyfunction!(nerf_volume_render_bwd, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
