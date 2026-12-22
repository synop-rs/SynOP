use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_nn::{
    AudioVisualSyncBlock, AxialAttention, AxialAttentionConfig, CausalConv3d, ConvTranspose1d,
    InvariantPointAttention, IpaConfig, MMDiTBlock, MMDiTConfig, Rigid3D, SnakeActivation,
    SplitMix64, SwinWindowAttention, TriangleAttention, TriangleAttnAxis, TriangleDirection,
    TriangleMultiplicativeUpdate,
};

use crate::python::{PyTensor, cpu_ctx};

use super::compute_err;

// ============================================================================
// Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

#[pyclass(name = "SwinWindowAttention")]
pub struct PySwinWindowAttention {
    inner: SwinWindowAttention,
}

#[pymethods]
impl PySwinWindowAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, window_size, shift_size=0, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        window_size: usize,
        shift_size: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SwinWindowAttention::new(&ctx, d_model, n_heads, window_size, shift_size, &mut rng)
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

#[pyclass(name = "AxialAttention")]
pub struct PyAxialAttention {
    inner: AxialAttention,
}

#[pymethods]
impl PyAxialAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, include_time_axis=false, causal_time=false, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        include_time_axis: bool,
        causal_time: bool,
        seed: u64,
    ) -> PyResult<Self> {
        if n_heads == 0 || d_model % n_heads != 0 {
            return Err(PyValueError::new_err("d_model must be divisible by n_heads > 0"));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = AxialAttentionConfig {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            include_time_axis,
            causal_time,
            qk_norm: true,
            use_bias: true,
            residual: true,
        };
        Ok(Self {
            inner: AxialAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward_2d(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_2d(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
    fn forward_3d(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_3d(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MMDiTBlock")]
pub struct PyMMDiTBlock {
    inner: MMDiTBlock,
}

#[pymethods]
impl PyMMDiTBlock {
    #[new]
    #[pyo3(signature = (d_model, d_cond, n_heads, d_ff=None, qk_norm=true, seed=42))]
    fn new(
        d_model: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        qk_norm: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = MMDiTConfig {
            d_model,
            d_cond,
            n_heads,
            d_ff: d_ff.unwrap_or(d_model * 4),
            qk_norm,
            norm_eps: 1e-6,
        };
        Ok(Self {
            inner: MMDiTBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward(&self, stream_a: &PyTensor, stream_b: &PyTensor, cond: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (ya, yb) = self
            .inner
            .forward(&ctx, &stream_a.inner, &stream_b.inner, &cond.inner)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: ya }, PyTensor { inner: yb }))
    }
}

#[pyclass(name = "AudioVisualSyncBlock")]
pub struct PyAudioVisualSyncBlock {
    inner: AudioVisualSyncBlock,
}

#[pymethods]
impl PyAudioVisualSyncBlock {
    #[new]
    #[pyo3(signature = (d_model, n_heads, temporal_sigma=0.25, seed=42))]
    fn new(d_model: usize, n_heads: usize, temporal_sigma: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: AudioVisualSyncBlock::new(&ctx, d_model, n_heads, temporal_sigma, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, video: &PyTensor, audio: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (yv, ya) = self
            .inner
            .forward(&ctx, &video.inner, &audio.inner)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: yv }, PyTensor { inner: ya }))
    }
}

#[pyclass(name = "CausalConv3d")]
pub struct PyCausalConv3d {
    inner: CausalConv3d,
}

#[pymethods]
impl PyCausalConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=(1,1,1), spatial_padding=(0,0), bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        stride: (usize, usize, usize),
        spatial_padding: (usize, usize),
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: CausalConv3d::new(
                &ctx,
                in_channels,
                out_channels,
                [kernel_size.0, kernel_size.1, kernel_size.2],
                [stride.0, stride.1, stride.2],
                [spatial_padding.0, spatial_padding.1],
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

#[pyclass(name = "ConvTranspose1d")]
pub struct PyConvTranspose1d {
    inner: ConvTranspose1d,
}

#[pymethods]
impl PyConvTranspose1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvTranspose1d::new(
                &ctx,
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                output_padding,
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

#[pyclass(name = "SnakeActivation")]
pub struct PySnakeActivation {
    inner: SnakeActivation,
}

#[pymethods]
impl PySnakeActivation {
    #[new]
    fn new(channels: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SnakeActivation::new(&ctx, channels).map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TriangleAttention")]
pub struct PyTriangleAttention {
    inner: TriangleAttention,
}

#[pymethods]
impl PyTriangleAttention {
    #[new]
    #[pyo3(signature = (c_z, c_hidden, n_heads, ending_node=false, seed=42))]
    fn new(
        c_z: usize,
        c_hidden: usize,
        n_heads: usize,
        ending_node: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let axis = if ending_node {
            TriangleAttnAxis::EndingNode
        } else {
            TriangleAttnAxis::StartingNode
        };
        Ok(Self {
            inner: TriangleAttention::new(&ctx, c_z, c_hidden, n_heads, axis, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TriangleMultiplicativeUpdate")]
pub struct PyTriangleMultiplicativeUpdate {
    inner: TriangleMultiplicativeUpdate,
}

#[pymethods]
impl PyTriangleMultiplicativeUpdate {
    #[new]
    #[pyo3(signature = (c_z, c_hidden, incoming=false, seed=42))]
    fn new(c_z: usize, c_hidden: usize, incoming: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let dir = if incoming {
            TriangleDirection::Incoming
        } else {
            TriangleDirection::Outgoing
        };
        Ok(Self {
            inner: TriangleMultiplicativeUpdate::new(&ctx, c_z, c_hidden, dir, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "InvariantPointAttention")]
pub struct PyInvariantPointAttention {
    inner: InvariantPointAttention,
}

#[pymethods]
impl PyInvariantPointAttention {
    #[new]
    #[pyo3(signature = (c_s, c_z, c_hidden, n_heads, n_qk_points=4, n_v_points=4, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        c_s: usize,
        c_z: usize,
        c_hidden: usize,
        n_heads: usize,
        n_qk_points: usize,
        n_v_points: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = IpaConfig {
            c_s,
            c_z,
            c_hidden,
            n_heads,
            n_qk_points,
            n_v_points,
        };
        Ok(Self {
            inner: InvariantPointAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward(
        &self,
        s: &PyTensor,
        z: &PyTensor,
        quats: &PyTensor,
        trans: &PyTensor,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let qv = quats.inner.to_f32_vec(&ctx).map_err(compute_err)?;
        let tv = trans.inner.to_f32_vec(&ctx).map_err(compute_err)?;
        let n = s.inner.dims()[0];
        if qv.len() != n * 4 || tv.len() != n * 3 {
            return Err(PyValueError::new_err("IPA expects quats [N, 4] and trans [N, 3]"));
        }
        let mut rot = Vec::with_capacity(n);
        let mut tr = Vec::with_capacity(n);
        for i in 0..n {
            rot.push(Rigid3D::rot_from_quat([qv[i * 4], qv[i * 4 + 1], qv[i * 4 + 2], qv[i * 4 + 3]]));
            tr.push([tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]]);
        }
        let frames = Rigid3D { rot, trans: tr };
        Ok(PyTensor {
            inner: self
                .inner
                .forward(&ctx, &s.inner, &z.inner, &frames)
                .map_err(compute_err)?,
        })
    }
}
