use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::{
    AudioVisualSyncBlock, AxialAttention, AxialAttentionConfig, CausalConv3d, ConvTranspose1d,
    InvariantPointAttention, IpaConfig, MMDiTBlock, MMDiTConfig, Rigid3D, SnakeActivation,
    SplitMix64, SwinWindowAttention, TriangleAttention, TriangleAttnAxis, TriangleDirection,
    TriangleMultiplicativeUpdate,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

// ============================================================================
// Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

#[napi]
pub struct NativeSwinWindowAttention {
    inner: SwinWindowAttention,
}
#[napi]
impl NativeSwinWindowAttention {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        window_size: u32,
        shift_size: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SwinWindowAttention::new(
                &ctx,
                d_model as usize,
                n_heads as usize,
                window_size as usize,
                shift_size.unwrap_or(0) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAxialAttention {
    inner: AxialAttention,
}
#[napi]
impl NativeAxialAttention {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        include_time_axis: Option<bool>,
        causal_time: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if n_heads == 0 || d_model % n_heads != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "d_model must be divisible by n_heads > 0",
            ));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = AxialAttentionConfig {
            d_model: d_model as usize,
            n_heads: n_heads as usize,
            head_dim: (d_model / n_heads) as usize,
            include_time_axis: include_time_axis.unwrap_or(false),
            causal_time: causal_time.unwrap_or(false),
            qk_norm: true,
            use_bias: true,
            residual: true,
        };
        Ok(Self {
            inner: AxialAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_2d(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_2d(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_3d(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_3d(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMMDiTBlock {
    inner: MMDiTBlock,
}
#[napi]
impl NativeMMDiTBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        qk_norm: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = MMDiTConfig {
            d_model: d_model as usize,
            d_cond: d_cond as usize,
            n_heads: n_heads as usize,
            d_ff: d_ff.unwrap_or(d_model * 4) as usize,
            qk_norm: qk_norm.unwrap_or(true),
            norm_eps: 1e-6,
        };
        Ok(Self {
            inner: MMDiTBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        stream_a: &NativeTensor,
        stream_b: &NativeTensor,
        cond: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (ya, yb) = self
            .inner
            .forward(&ctx, stream_a.tensor_ref()?, stream_b.tensor_ref()?, cond.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![NativeTensor::from_inner(ya), NativeTensor::from_inner(yb)])
    }
}

#[napi]
pub struct NativeAudioVisualSyncBlock {
    inner: AudioVisualSyncBlock,
}
#[napi]
impl NativeAudioVisualSyncBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        temporal_sigma: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: AudioVisualSyncBlock::new(
                &ctx,
                d_model as usize,
                n_heads as usize,
                temporal_sigma.unwrap_or(0.25) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, video: &NativeTensor, audio: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (yv, ya) = self
            .inner
            .forward(&ctx, video.tensor_ref()?, audio.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![NativeTensor::from_inner(yv), NativeTensor::from_inner(ya)])
    }
}

#[napi]
pub struct NativeCausalConv3d {
    inner: CausalConv3d,
}
#[napi]
impl NativeCausalConv3d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        spatial_padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if kernel_size.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "kernel_size must have length 3"));
        }
        let st = match stride {
            Some(v) if v.len() == 3 => [v[0] as usize, v[1] as usize, v[2] as usize],
            None => [1, 1, 1],
            _ => return Err(Error::new(Status::InvalidArg, "stride must have length 3")),
        };
        let sp = match spatial_padding {
            Some(v) if v.len() == 2 => [v[0] as usize, v[1] as usize],
            None => [0, 0],
            _ => return Err(Error::new(Status::InvalidArg, "spatial_padding must have length 2")),
        };
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: CausalConv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                [kernel_size[0] as usize, kernel_size[1] as usize, kernel_size[2] as usize],
                st,
                sp,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConvTranspose1d {
    inner: ConvTranspose1d,
}
#[napi]
impl NativeConvTranspose1d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: u32,
        stride: Option<u32>,
        padding: Option<u32>,
        output_padding: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: ConvTranspose1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                kernel_size as usize,
                stride.unwrap_or(1) as usize,
                padding.unwrap_or(0) as usize,
                output_padding.unwrap_or(0) as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSnakeActivation {
    inner: SnakeActivation,
}
#[napi]
impl NativeSnakeActivation {
    #[napi(constructor)]
    pub fn new(channels: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SnakeActivation::new(&ctx, channels as usize).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTriangleAttention {
    inner: TriangleAttention,
}
#[napi]
impl NativeTriangleAttention {
    #[napi(constructor)]
    pub fn new(
        c_z: u32,
        c_hidden: u32,
        n_heads: u32,
        ending_node: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let axis = if ending_node.unwrap_or(false) {
            TriangleAttnAxis::EndingNode
        } else {
            TriangleAttnAxis::StartingNode
        };
        Ok(Self {
            inner: TriangleAttention::new(
                &ctx,
                c_z as usize,
                c_hidden as usize,
                n_heads as usize,
                axis,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, z: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, z.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTriangleMultiplicativeUpdate {
    inner: TriangleMultiplicativeUpdate,
}
#[napi]
impl NativeTriangleMultiplicativeUpdate {
    #[napi(constructor)]
    pub fn new(
        c_z: u32,
        c_hidden: u32,
        incoming: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let dir = if incoming.unwrap_or(false) {
            TriangleDirection::Incoming
        } else {
            TriangleDirection::Outgoing
        };
        Ok(Self {
            inner: TriangleMultiplicativeUpdate::new(
                &ctx,
                c_z as usize,
                c_hidden as usize,
                dir,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, z: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, z.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeInvariantPointAttention {
    inner: InvariantPointAttention,
}
#[napi]
impl NativeInvariantPointAttention {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c_s: u32,
        c_z: u32,
        c_hidden: u32,
        n_heads: u32,
        n_qk_points: Option<u32>,
        n_v_points: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = IpaConfig {
            c_s: c_s as usize,
            c_z: c_z as usize,
            c_hidden: c_hidden as usize,
            n_heads: n_heads as usize,
            n_qk_points: n_qk_points.unwrap_or(4) as usize,
            n_v_points: n_v_points.unwrap_or(4) as usize,
        };
        Ok(Self {
            inner: InvariantPointAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        s: &NativeTensor,
        z: &NativeTensor,
        quats: &NativeTensor,
        trans: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let qv = quats.tensor_ref()?.to_f32_vec(&ctx).map_err(compute_err)?;
        let tv = trans.tensor_ref()?.to_f32_vec(&ctx).map_err(compute_err)?;
        let n = s.tensor_ref()?.dims()[0];
        if qv.len() != n * 4 || tv.len() != n * 3 {
            return Err(Error::new(Status::InvalidArg, "IPA expects quats [N, 4] and trans [N, 3]"));
        }
        let mut rot = Vec::with_capacity(n);
        let mut tr = Vec::with_capacity(n);
        for i in 0..n {
            rot.push(Rigid3D::rot_from_quat([qv[i * 4], qv[i * 4 + 1], qv[i * 4 + 2], qv[i * 4 + 3]]));
            tr.push([tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]]);
        }
        let frames = Rigid3D { rot, trans: tr };
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, s.tensor_ref()?, z.tensor_ref()?, &frames)
                .map_err(compute_err)?,
        ))
    }
}
