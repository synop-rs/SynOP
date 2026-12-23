//! Core L4 neural network layers (`Embedding`, `Linear`, `RmsNorm`) with deterministic
//! cross-device initialization and unified autograd training / zero-tape inference paths.

use synop_math::{Tape, TrackedTensor};
use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, add_bias, embedding, matmul,
    matmul_typed, quant_matmul, rmsnorm,
};
use synop_dtype::{CustomQuantId, QuantScheme, ScalarDType};

/// Deterministic PRNG for bit-identical initial weights across CPU and GPU.
/// Backed by SplitMix64 state with cached 53-bit paired Box-Muller Gaussian and unbiased Lemire
/// bounded integers (preserves backward-compatible API while eliminating 50% Box-Muller waste).
pub struct SplitMix64 {
    state: u64,
    normal_spare: Option<f64>,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            normal_spare: None,
        }
    }

    /// Creates a `SplitMix64` seeded cleanly from a domain-separated L0 `PhiloxKey`.
    pub const fn from_philox_key(pk: synop_dtype::PhiloxKey) -> Self {
        let s = synop_dtype::Philox4x32::sample_u64(pk, 0);
        Self {
            state: s,
            normal_spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Strict open-interval `(0, 1)` uniform `f32` (24-bit).
    pub fn next_f32_open(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    /// Strict open-interval `(0, 1)` uniform `f64` (full 53-bit IEEE-754 mantissa).
    pub fn next_f64_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0f64 / 9_007_199_254_740_992.0f64)
    }

    /// Unbiased bounded `u64` in `[0, bound)` via Lemire's exact 128-bit rejection method.
    pub fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let x = self.next_u64() as u128;
            let m = x.wrapping_mul(bound as u128);
            if (m as u64) >= threshold {
                return (m >> 64) as u64;
            }
        }
    }

    /// Standard normal sample scaled by `std` via 53-bit paired Box-Muller (caches `sin` spare).
    pub fn next_normal(&mut self, std: f32) -> f32 {
        let z = if let Some(spare) = self.normal_spare.take() {
            spare
        } else {
            let u1 = self.next_f64_open();
            let u2 = self.next_f64_open();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = core::f64::consts::TAU * u2;
            self.normal_spare = Some(r * theta.sin());
            r * theta.cos()
        };
        (z * (std as f64)) as f32
    }

    pub fn normal_vec(&mut self, len: usize, std: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_normal(std));
        }
        out
    }
}

/// Token Embedding lookup table (`[vocab_size, d_model]`).
pub struct Embedding {
    pub weight: DenseTensor,
}

impl Embedding {
    pub fn new(
        ctx: &ComputeContext,
        vocab_size: usize,
        d_model: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let std = 1.0 / (d_model as f32).sqrt();
        let data = rng.normal_vec(vocab_size * d_model, std);
        let weight = DenseTensor::from_f32_slice(ctx, &[vocab_size as i64, d_model as i64], &data)?;
        Ok(Self { weight })
    }

    /// Training forward pass: registers `weight` leaf into `param_leaves` and records `embedding`.
    pub fn forward_train(
        &self,
        tape: &mut Tape,
        ids: &DenseTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        tape.embedding(&w, ids)
    }

    /// Zero-tape inference forward pass.
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        ids: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        embedding(ctx, &self.weight, ids)
    }
}

/// Linear projection (`weight: [out_features, in_features]`, optional `bias: [out_features]`,
/// computes `x @ weight^T + bias`). Accepts 2D `[N, D_in]` or 3D `[B, S, D_in]` inputs seamlessly.
pub struct Linear {
    pub weight: DenseTensor,
    pub bias: Option<DenseTensor>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    /// Creates a bias-free Linear layer (e.g. LLaMA / modern Transformer projections).
    pub fn new(
        ctx: &ComputeContext,
        in_features: usize,
        out_features: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let std = 1.0 / (in_features as f32).sqrt();
        let data = rng.normal_vec(out_features * in_features, std);
        let weight =
            DenseTensor::from_f32_slice(ctx, &[out_features as i64, in_features as i64], &data)?;
        Ok(Self {
            weight,
            bias: None,
            in_features,
            out_features,
        })
    }

    /// Creates a standard PyTorch Linear layer with learnable zero-initialized bias `[out_features]`.
    pub fn new_with_bias(
        ctx: &ComputeContext,
        in_features: usize,
        out_features: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let mut lin = Self::new(ctx, in_features, out_features, rng)?;
        lin.bias = Some(DenseTensor::zeros_f32(ctx, &[out_features as i64])?);
        Ok(lin)
    }

    /// Training forward pass: flattens 3D `[B, S, D_in]` -> 2D `[B*S, D_in]` so `dW` is exact 2D
    /// `[D_out, D_in]` and `MixedBf16` AMP executes on `cuBLASLt` BF16 Tensor Cores.
    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        let b_leaf = self.bias.as_ref().map(|b| {
            let bl = tape.leaf(b.clone(), true);
            param_leaves.push(bl.clone());
            bl
        });
        let y = match x.data().rank() {
            2 => tape.matmul(x, &w, true)?,
            3 => {
                let d = x.data().dims();
                let (b, s, k) = (d[0], d[1], d[2]);
                if k != self.in_features {
                    return Err(ComputeError::InvalidArgument("Linear in_features mismatch"));
                }
                let x2d = tape.reshape(x, &[(b * s) as i64, k as i64])?;
                let y2d = tape.matmul(&x2d, &w, true)?;
                tape.reshape(&y2d, &[b as i64, s as i64, self.out_features as i64])?
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "Linear expects 2D [N, D] or 3D [B, S, D] input",
                ))
            }
        };
        if let Some(bl) = b_leaf {
            let last_axis = y.data().rank() - 1;
            tape.add_bias(&y, &bl, last_axis)
        } else {
            Ok(y)
        }
    }

    /// Quantizes this `Linear` layer's weight into ANY of Layer 0's 26 built-in [`QuantScheme`]s
    /// (GGUF, NVFP4, MXFP4/6/8, NF4, BnbFP4, HQQ, AWQ, GPTQ, BitNet158) via Layer 1 `DenseTensor::quantize`.
    pub fn quantize_block(&self, ctx: &ComputeContext, scheme: QuantScheme) -> ComputeResult<Self> {
        let qw = self.weight.quantize(ctx, scheme)?;
        Ok(Self {
            weight: qw,
            bias: self.bias.clone(),
            in_features: self.in_features,
            out_features: self.out_features,
        })
    }

    /// Quantizes this `Linear` layer's weight into ANY open Layer 0 [`CustomQuantId`] registered in
    /// `synop_dtype::CustomQuantRegistry` via Layer 1 `DenseTensor::quantize_custom`.
    pub fn quantize_custom(
        &self,
        ctx: &ComputeContext,
        custom_id: CustomQuantId,
    ) -> ComputeResult<Self> {
        let qw = self.weight.quantize_custom(ctx, custom_id)?;
        Ok(Self {
            weight: qw,
            bias: self.bias.clone(),
            in_features: self.in_features,
            out_features: self.out_features,
        })
    }

    fn linear_mm_with_weight(
        ctx: &ComputeContext,
        x2d: &DenseTensor,
        weight: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if !weight.is_dense() {
            quant_matmul(ctx, x2d, weight)
        } else if x2d.dtype() == ScalarDType::F32 && weight.dtype() == ScalarDType::F32 {
            matmul(ctx, x2d, weight, true)
        } else {
            matmul_typed(ctx, x2d, weight, true)
        }
    }

    /// Zero-tape inference forward pass using explicitly resolved `weight` & optional `bias`
    /// (used by Layer 3 `UnaryModule::forward_infer_with_overlay` and Layer 4 `AdapterBank`/`WeightBank`).
    /// Seamlessly dispatches dense F32, typed multi-DType F64/BF16/F16, 26× `BlockQuantized`, and OOT `CustomQuant`!
    pub fn forward_infer_with_weights(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        weight: &DenseTensor,
        bias: Option<&DenseTensor>,
    ) -> ComputeResult<DenseTensor> {
        // Fast path: fuse GEMM + Bias into a single hardware BLAS epilogue kernel (0 intermediate VRAM!).
        let can_fuse_bias = bias.is_some()
            && weight.is_dense()
            && ctx.blas_epilogue_service().is_some()
            && x.dtype() == weight.dtype()
            && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16);
        if can_fuse_bias {
            return match x.rank() {
                2 => synop_compute::matmul_epilogue(
                    ctx,
                    x,
                    weight,
                    true,
                    bias,
                    synop_compute::MatmulEpilogue::None,
                ),
                3 => {
                    let d = x.dims();
                    let (b, s, k) = (d[0], d[1], d[2]);
                    if k != self.in_features {
                        return Err(ComputeError::InvalidArgument("Linear in_features mismatch"));
                    }
                    let x2d = x.reshape(&[(b * s) as i64, k as i64])?;
                    let y2d = synop_compute::matmul_epilogue(
                        ctx,
                        &x2d,
                        weight,
                        true,
                        bias,
                        synop_compute::MatmulEpilogue::None,
                    )?;
                    y2d.reshape(&[b as i64, s as i64, self.out_features as i64])
                }
                _ => Err(ComputeError::InvalidArgument(
                    "Linear expects 2D [N, D] or 3D [B, S, D] input",
                )),
            };
        }

        let y = match x.rank() {
            2 => Self::linear_mm_with_weight(ctx, x, weight)?,
            3 => {
                let d = x.dims();
                let (b, s, k) = (d[0], d[1], d[2]);
                if k != self.in_features {
                    return Err(ComputeError::InvalidArgument("Linear in_features mismatch"));
                }
                let x2d = x.reshape(&[(b * s) as i64, k as i64])?;
                let y2d = Self::linear_mm_with_weight(ctx, &x2d, weight)?;
                y2d.reshape(&[b as i64, s as i64, self.out_features as i64])?
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "Linear expects 2D [N, D] or 3D [B, S, D] input",
                ))
            }
        };
        if let Some(b) = bias {
            add_bias(ctx, &y, b, y.rank() - 1)
        } else {
            Ok(y)
        }
    }

    /// Zero-tape inference forward pass (seamlessly dispatches dense F32, typed multi-DType F64/BF16/F16,
    /// 26 built-in `BlockQuantized`, and OOT `CustomQuant` weights through Layer 1!).
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        self.forward_infer_with_weights(ctx, x, &self.weight, self.bias.as_ref())
    }
}

/// Root Mean Square Layer Normalization (`weight: [d_model]`).
pub struct RmsNorm {
    pub weight: DenseTensor,
    pub eps: f32,
}

impl RmsNorm {
    pub fn new(ctx: &ComputeContext, d_model: usize, eps: f32) -> ComputeResult<Self> {
        let ones = vec![1.0f32; d_model];
        let weight = DenseTensor::from_f32_slice(ctx, &[d_model as i64], &ones)?;
        Ok(Self { weight, eps })
    }

    pub fn forward_train(
        &self,
        tape: &mut Tape,
        x: &TrackedTensor,
        param_leaves: &mut Vec<TrackedTensor>,
    ) -> ComputeResult<TrackedTensor> {
        let w = tape.leaf(self.weight.clone(), true);
        param_leaves.push(w.clone());
        tape.rmsnorm(x, &w, self.eps)
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let (y, _rstd) = rmsnorm(ctx, x, &self.weight, self.eps)?;
        Ok(y)
    }
}
