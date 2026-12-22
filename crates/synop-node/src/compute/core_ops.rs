use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    Generator, GeneratorArg, activation, add, argmax_dim, bernoulli_tensor, cat_dim, cumsum_dim,
    geglu, groupnorm, layernorm, log_softmax, logsumexp_dim, masked_fill, matmul, mean_dim, mul,
    multinomial_rows, permute_nd, promote_dtypes, rand_tensor, randn_tensor,
    resolve_dispatch_mode, resolve_domain_route, resolve_flash_attention_version, rmsnorm, sdpa,
    slice_dim, softmax, stack_dim, sub, sum_dim, swiglu, topk_dim, tril_triu, unary_math,
    var_dim, where_select,
};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::GpuArchProfile;
use synop_opschema::OpDomainTag;

use crate::{NativeTensor, compute_err, cpu_ctx};
use crate::foundation::parse_dtype;

use super::helpers::{parse_activation, parse_unary, resolve_dim};

/// Counter-based Philox tensor RNG (`synop_compute::Generator`).
#[napi]
pub struct NativeGenerator {
    inner: Generator,
}

#[napi]
impl NativeGenerator {
    #[napi(constructor)]
    pub fn new(seed: Option<BigInt>, domain: Option<BigInt>) -> Self {
        let s = seed.map_or(42, |b| b.get_u64().1);
        let inner = match domain {
            Some(d) => Generator::with_domain(s, d.get_u64().1),
            None => Generator::manual_seed(s),
        };
        Self { inner }
    }

    #[napi]
    pub fn manual_seed(&mut self, seed: BigInt) {
        self.inner.reseed(seed.get_u64().1);
    }

    #[napi]
    pub fn rand(&mut self, shape: Vec<i64>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = rand_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn randn(&mut self, shape: Vec<i64>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = randn_tensor(&ctx, &shape, GeneratorArg::Single(&mut self.inner))
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn bernoulli(&mut self, probs: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let t = bernoulli_tensor(&ctx, probs.tensor_ref()?, &mut self.inner).map_err(compute_err)?;
        Ok(NativeTensor::from_inner(t))
    }

    #[napi]
    pub fn multinomial_rows(
        &mut self,
        probs_2d: Float32Array,
        rows: u32,
        cols: u32,
        num_samples: u32,
        replacement: Option<bool>,
    ) -> Result<Vec<Vec<u32>>> {
        multinomial_rows(
            probs_2d.as_ref(),
            rows as usize,
            cols as usize,
            num_samples as usize,
            replacement.unwrap_or(true),
            &mut self.inner,
        )
        .map_err(compute_err)
    }
}

#[napi]
pub fn compute_promote_dtypes(a: String, b: String) -> Result<String> {
    let da = parse_dtype(&a)?;
    let db = parse_dtype(&b)?;
    let out = promote_dtypes(da, db).map_err(compute_err)?;
    Ok(out.canonical_name().to_string())
}

#[napi]
pub fn compute_resolve_flash_attn_version(major: u32, minor: u32) -> Result<String> {
    let profile = GpuArchProfile::from_cuda_sm(major as u16, minor as u16);
    let ver = resolve_flash_attention_version(&profile, None).map_err(compute_err)?;
    Ok(ver.as_str().to_string())
}

#[napi(object)]
pub struct ComputeDispatchInfo {
    pub mode: String,
    pub route: String,
}

#[napi]
pub fn compute_resolve_dispatch() -> Result<ComputeDispatchInfo> {
    let ctx = cpu_ctx()?;
    let m = resolve_dispatch_mode(&ctx).map_err(compute_err)?;
    let r = resolve_domain_route(&ctx, OpDomainTag::LINALG, StorageFormat::Dense(ScalarDType::F32))
        .map_err(compute_err)?;
    Ok(ComputeDispatchInfo {
        mode: format!("{m:?}"),
        route: format!("{r:?}"),
    })
}

#[napi]
pub fn compute_add(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        add(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sub(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        sub(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mul(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        mul(&ctx, a.tensor_ref()?, b.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_matmul(
    a: &NativeTensor,
    b: &NativeTensor,
    transpose_b: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        matmul(&ctx, a.tensor_ref()?, b.tensor_ref()?, transpose_b.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_softmax(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        softmax(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_log_softmax(x: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        log_softmax(&ctx, x.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_rmsnorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _rstd) = rmsnorm(&ctx, x.tensor_ref()?, weight.tensor_ref()?, eps.unwrap_or(1e-5) as f32)
        .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_layernorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    bias: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _, _) = layernorm(
        &ctx,
        x.tensor_ref()?,
        weight.tensor_ref()?,
        bias.tensor_ref()?,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_groupnorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    bias: &NativeTensor,
    num_groups: u32,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let (y, _, _) = groupnorm(
        &ctx,
        x.tensor_ref()?,
        weight.tensor_ref()?,
        bias.tensor_ref()?,
        num_groups as usize,
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(y))
}

#[napi]
pub fn compute_swiglu(gate: &NativeTensor, up: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        swiglu(&ctx, gate.tensor_ref()?, up.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_geglu(gate: &NativeTensor, up: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        geglu(&ctx, gate.tensor_ref()?, up.tensor_ref()?).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_activation(
    x: &NativeTensor,
    kind: String,
    alpha: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let op = parse_activation(&kind, alpha.unwrap_or(0.01) as f32)?;
    Ok(NativeTensor::from_inner(
        activation(&ctx, x.tensor_ref()?, op).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_unary_math(
    x: &NativeTensor,
    op: String,
    p1: Option<f64>,
    p2: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let uop = parse_unary(&op, p1.unwrap_or(0.0) as f32, p2.unwrap_or(1.0) as f32)?;
    Ok(NativeTensor::from_inner(
        unary_math(&ctx, x.tensor_ref()?, uop).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_sum_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        sum_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_mean_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        mean_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_var_dim(
    x: &NativeTensor,
    dim: i32,
    unbiased: Option<bool>,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        var_dim(&ctx, xr, d, unbiased.unwrap_or(true), keepdim.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_argmax_dim(x: &NativeTensor, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        argmax_dim(&ctx, xr, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cat_dim(tensors: Vec<&NativeTensor>, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    if tensors.is_empty() {
        return Err(Error::new(Status::InvalidArg, "cat_dim requires non-empty tensor list"));
    }
    let mut refs = Vec::with_capacity(tensors.len());
    for t in tensors {
        refs.push(t.tensor_ref()?);
    }
    let d = resolve_dim(refs[0].rank(), dim)?;
    Ok(NativeTensor::from_inner(
        cat_dim(&ctx, &refs, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_stack_dim(tensors: Vec<&NativeTensor>, dim: i32) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    if tensors.is_empty() {
        return Err(Error::new(Status::InvalidArg, "stack_dim requires non-empty tensor list"));
    }
    let mut refs = Vec::with_capacity(tensors.len());
    for t in tensors {
        refs.push(t.tensor_ref()?);
    }
    let d = resolve_dim(refs[0].rank() + 1, dim)?;
    Ok(NativeTensor::from_inner(
        stack_dim(&ctx, &refs, d).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_slice_dim(
    x: &NativeTensor,
    dim: i32,
    start: u32,
    end: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        slice_dim(&ctx, xr, d, start as usize, end as usize).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_permute_nd(x: &NativeTensor, order: Vec<u32>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let perm: Vec<usize> = order.into_iter().map(|d| d as usize).collect();
    Ok(NativeTensor::from_inner(
        permute_nd(&ctx, x.tensor_ref()?, &perm).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_cumsum_dim(
    x: &NativeTensor,
    dim: i32,
    reverse: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        cumsum_dim(&ctx, xr, d, reverse.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_logsumexp_dim(
    x: &NativeTensor,
    dim: i32,
    keepdim: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    Ok(NativeTensor::from_inner(
        logsumexp_dim(&ctx, xr, d, keepdim.unwrap_or(false)).map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_where_select(
    cond: &NativeTensor,
    a: &NativeTensor,
    b: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        where_select(&ctx, cond.tensor_ref()?, a.tensor_ref()?, b.tensor_ref()?)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_masked_fill(
    x: &NativeTensor,
    mask: &NativeTensor,
    fill_val: f64,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        masked_fill(&ctx, x.tensor_ref()?, mask.tensor_ref()?, fill_val as f32)
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_tril_triu(
    x: &NativeTensor,
    diagonal: Option<i32>,
    upper: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    Ok(NativeTensor::from_inner(
        tril_triu(&ctx, x.tensor_ref()?, diagonal.unwrap_or(0), upper.unwrap_or(false))
            .map_err(compute_err)?,
    ))
}

#[napi]
pub fn compute_topk_dim(
    x: &NativeTensor,
    k: u32,
    dim: i32,
    largest: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let xr = x.tensor_ref()?;
    let d = resolve_dim(xr.rank(), dim)?;
    let (vals, idx) = topk_dim(&ctx, xr, k as usize, d, largest.unwrap_or(true))
        .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(vals),
        NativeTensor::from_inner(idx),
    ])
}

#[napi]
pub fn compute_sdpa(
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    is_causal: Option<bool>,
) -> Result<Vec<NativeTensor>> {
    let ctx = cpu_ctx()?;
    let (out, lse) = sdpa(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        is_causal.unwrap_or(false),
    )
    .map_err(compute_err)?;
    Ok(vec![
        NativeTensor::from_inner(out),
        NativeTensor::from_inner(lse),
    ])
}
