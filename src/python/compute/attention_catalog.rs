use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::python::{PyTensor, cpu_ctx};

use super::compute_err;

#[pyfunction(name = "sdpa_cached")]
#[pyo3(signature = (q, k_cache, v_cache, valid_kv_len, is_causal=true))]
pub(super) fn py_sdpa_cached(
    q: &PyTensor,
    k_cache: &PyTensor,
    v_cache: &PyTensor,
    valid_kv_len: usize,
    is_causal: bool,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) =
        synop_compute::sdpa_cached(&ctx, &q.inner, &k_cache.inner, &v_cache.inner, valid_kv_len, is_causal)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "flash_attn_varlen")]
#[pyo3(signature = (q, k, v, cu_seqlens_q, cu_seqlens_k, scale, is_causal=true, sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_flash_attn_varlen(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    cu_seqlens_q: &PyTensor,
    cu_seqlens_k: &PyTensor,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let params = synop_compute::VarlenFlashAttnParams {
        scale,
        is_causal,
        sliding_window,
        logit_softcap,
    };
    let (o, lse) = synop_compute::flash_attn_varlen(
        &ctx, &q.inner, &k.inner, &v.inner, &cu_seqlens_q.inner, &cu_seqlens_k.inner, &params,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "flash_attn_dispatch")]
#[pyo3(signature = (q, k, v, scale, is_causal=false, sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_flash_attn_dispatch<'py>(
    py: Python<'py>,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    scale: f32,
    is_causal: bool,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor, Bound<'py, PyDict>)> {
    let ctx = cpu_ctx()?;
    let desc = synop_compute::FlashAttnCallDesc {
        q: &q.inner,
        k: &k.inner,
        v: &v.inner,
        is_causal,
        scale,
        sliding_window,
        logit_softcap,
        requested_version: None,
    };
    let (o, lse, rec): (_, _, synop_compute::FlashAttnExecReceipt) =
        synop_compute::flash_attn_dispatch(&ctx, &desc).map_err(compute_err)?;
    let d = PyDict::new(py);
    d.set_item("selected_version", format!("{:?}", rec.version))?;
    d.set_item("provider_name", rec.backend_name)?;
    d.set_item("arch_family", format!("{:?}", rec.arch_family))?;
    d.set_item("sm_arch", rec.sm_arch)?;
    d.set_item("used_external_port", rec.used_external_port)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }, d))
}

#[pyfunction(name = "linear_attention_recurrence")]
#[pyo3(signature = (q, k, v, alpha, beta, mode="additive", k_erase=None, init_state=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_linear_attention_recurrence(
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    alpha: &PyTensor,
    beta: &PyTensor,
    mode: &str,
    k_erase: Option<&PyTensor>,
    init_state: Option<&PyTensor>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let m = match mode.to_ascii_lowercase().as_str() {
        "additive" => synop_compute::LinearAttnRecurrenceMode::Additive,
        "gated_delta" | "delta" => synop_compute::LinearAttnRecurrenceMode::GatedDelta,
        other => return Err(PyValueError::new_err(format!("unknown LinearAttnRecurrenceMode '{other}'"))),
    };
    let (o, st) = synop_compute::linear_attention_recurrence(
        &ctx,
        &q.inner,
        &k.inner,
        k_erase.map(|t| &t.inner),
        &v.inner,
        &alpha.inner,
        &beta.inner,
        init_state.map(|t| &t.inner),
        m,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: st }))
}

#[pyfunction(name = "paged_kv_scatter")]
#[pyo3(signature = (k_new, v_new, slot_mapping, k_cache, v_cache, mode="f32"))]
pub(super) fn py_paged_kv_scatter(
    k_new: &PyTensor,
    v_new: &PyTensor,
    slot_mapping: &PyTensor,
    k_cache: &mut PyTensor,
    v_cache: &mut PyTensor,
    mode: &str,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    let km = match mode.to_ascii_lowercase().as_str() {
        "f32" => synop_compute::KvCacheStorageMode::F32,
        "int8" | "int8_per_token" => synop_compute::KvCacheStorageMode::Int8PerToken,
        "fp8" | "fp8_e4m3_per_token" => synop_compute::KvCacheStorageMode::Fp8E4M3PerToken,
        other => return Err(PyValueError::new_err(format!("unknown KvCacheStorageMode '{other}'"))),
    };
    synop_compute::paged_kv_scatter(
        &ctx, &k_new.inner, &v_new.inner, &slot_mapping.inner, &mut k_cache.inner, &mut v_cache.inner,
        None, None, km,
    )
    .map_err(compute_err)
}

#[pyfunction(name = "paged_attention_splitk")]
#[pyo3(signature = (q, k_cache, v_cache, block_tables, context_lens, scale, num_splits=1, mode="f32", sliding_window=None, logit_softcap=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_paged_attention_splitk(
    q: &PyTensor,
    k_cache: &PyTensor,
    v_cache: &PyTensor,
    block_tables: &PyTensor,
    context_lens: &PyTensor,
    scale: f32,
    num_splits: usize,
    mode: &str,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let kv_mode = match mode.to_ascii_lowercase().as_str() {
        "f32" => synop_compute::KvCacheStorageMode::F32,
        "int8" | "int8_per_token" => synop_compute::KvCacheStorageMode::Int8PerToken,
        "fp8" | "fp8_e4m3_per_token" => synop_compute::KvCacheStorageMode::Fp8E4M3PerToken,
        other => return Err(PyValueError::new_err(format!("unknown KvCacheStorageMode '{other}'"))),
    };
    let params = synop_compute::PagedAttentionParams {
        scale,
        num_splits: num_splits.max(1),
        kv_mode,
        sliding_window,
        logit_softcap,
    };
    let (o, lse) = synop_compute::paged_attention_splitk(
        &ctx, &q.inner, &k_cache.inner, &v_cache.inner, None, None, &block_tables.inner, &context_lens.inner, &params,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "absorbed_mla_paged_attention")]
pub(super) fn py_absorbed_mla_paged_attention(
    q_absorbed: &PyTensor,
    c_kv_cache: &PyTensor,
    block_tables: &PyTensor,
    context_lens: &PyTensor,
    scale: f32,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = synop_compute::absorbed_mla_paged_attention(
        &ctx, &q_absorbed.inner, &c_kv_cache.inner, &block_tables.inner, &context_lens.inner, scale,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "msa2_shared_kv_sparse_attn_fwd")]
pub(super) fn py_msa2_shared_kv_sparse_attn_fwd(
    q: &PyTensor,
    kv_shared: &PyTensor,
    topk_blocks: &PyTensor,
    d_r: usize,
    block_tokens: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (o, lse) = synop_compute::msa2_shared_kv_sparse_attn_fwd(
        &ctx, &q.inner, &kv_shared.inner, &topk_blocks.inner, d_r, block_tokens,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: o }, PyTensor { inner: lse }))
}

#[pyfunction(name = "msa2_shared_kv_sparse_attn_bwd")]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_msa2_shared_kv_sparse_attn_bwd(
    q: &PyTensor,
    kv_shared: &PyTensor,
    out: &PyTensor,
    lse: &PyTensor,
    d_out: &PyTensor,
    topk_blocks: &PyTensor,
    d_r: usize,
    block_tokens: usize,
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dq, dkv) = synop_compute::msa2_shared_kv_sparse_attn_bwd(
        &ctx, &q.inner, &kv_shared.inner, &out.inner, &lse.inner, &d_out.inner, &topk_blocks.inner, d_r, block_tokens,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dq }, PyTensor { inner: dkv }))
}

#[pyfunction(name = "magisparse_fragment_attn_fwd")]
pub(super) fn py_magisparse_fragment_attn_fwd(
    q_local: &PyTensor,
    kv_all: &PyTensor,
    frag_table_i32: Vec<i32>,
    valid_q: usize,
    d_r: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    Ok(PyTensor {
        inner: synop_compute::magisparse_fragment_attn_fwd(
            &ctx, &q_local.inner, &kv_all.inner, &frag_table_i32, valid_q, d_r,
        )
        .map_err(compute_err)?,
    })
}

#[pyfunction(name = "quantized_linear_q4_0")]
pub(super) fn py_quantized_linear_q4_0(
    x: &PyTensor,
    weight_f32: Vec<f32>,
    out_features: usize,
    in_features: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let qw = synop_compute::QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, &weight_f32)
        .map_err(compute_err)?;
    Ok(PyTensor {
        inner: synop_compute::quantized_linear_q4_0(&ctx, &x.inner, &qw).map_err(compute_err)?,
    })
}

#[pyfunction(name = "sparse_conv3d_rulebook")]
#[pyo3(signature = (coords, feats, weight, kernel_size=[3, 3, 3], bias=None))]
pub(super) fn py_sparse_conv3d_rulebook(
    coords: Vec<[i32; 4]>,
    feats: &PyTensor,
    weight: &PyTensor,
    kernel_size: [usize; 3],
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let rb = synop_compute::VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
    Ok(PyTensor {
        inner: synop_compute::sparse_conv3d_rulebook(&ctx, &feats.inner, &weight.inner, bias.map(|b| &b.inner), &rb)
            .map_err(compute_err)?,
    })
}

#[pyfunction(name = "sparse_conv3d_rulebook_bwd")]
#[pyo3(signature = (coords, dy, feats, weight, kernel_size=[3, 3, 3], has_bias=false))]
pub(super) fn py_sparse_conv3d_rulebook_bwd(
    coords: Vec<[i32; 4]>,
    dy: &PyTensor,
    feats: &PyTensor,
    weight: &PyTensor,
    kernel_size: [usize; 3],
    has_bias: bool,
) -> PyResult<(PyTensor, PyTensor, Option<PyTensor>)> {
    let ctx = cpu_ctx()?;
    let rb = synop_compute::VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
    let (df, dw, db) =
        synop_compute::sparse_conv3d_rulebook_bwd(&ctx, &dy.inner, &feats.inner, &weight.inner, has_bias, &rb)
            .map_err(compute_err)?;
    Ok((PyTensor { inner: df }, PyTensor { inner: dw }, db.map(|inner| PyTensor { inner })))
}

#[pyfunction(name = "nerf_volume_render_bwd_tensor")]
#[pyo3(signature = (d_rgb, sigmas, rgbs, deltas, n_rays, n_samples, bg_rgb=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_nerf_volume_render_bwd_tensor(
    d_rgb: &PyTensor,
    sigmas: &PyTensor,
    rgbs: &PyTensor,
    deltas: &PyTensor,
    n_rays: usize,
    n_samples: usize,
    bg_rgb: [f32; 3],
) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (dsig, drgb) = synop_compute::nerf_volume_render_bwd_tensor(
        &ctx, &d_rgb.inner, &sigmas.inner, &rgbs.inner, &deltas.inner, n_rays, n_samples, bg_rgb,
    )
    .map_err(compute_err)?;
    Ok((PyTensor { inner: dsig }, PyTensor { inner: drgb }))
}

#[pyfunction(name = "ball_query_gpu")]
#[allow(clippy::too_many_arguments)]
pub(super) fn py_ball_query_gpu(
    points: &PyTensor,
    queries: &PyTensor,
    b: usize,
    n: usize,
    m: usize,
    d: usize,
    radius: f32,
    max_samples: usize,
) -> PyResult<Option<PyTensor>> {
    let ctx = cpu_ctx()?;
    let out = synop_compute::ball_query_gpu(&ctx, &points.inner, &queries.inner, b, n, m, d, radius, max_samples)
        .map_err(compute_err)?;
    Ok(out.map(|inner| PyTensor { inner }))
}

#[pyfunction(name = "scatter_sum_gpu")]
pub(super) fn py_scatter_sum_gpu(src: &PyTensor, index: Vec<i32>, num_nodes: usize) -> PyResult<Option<PyTensor>> {
    let ctx = cpu_ctx()?;
    let out = synop_compute::scatter_sum_gpu(&ctx, &src.inner, &index, num_nodes).map_err(compute_err)?;
    Ok(out.map(|inner| PyTensor { inner }))
}

#[pyfunction(name = "parallel_sum_squares")]
#[pyo3(signature = (values, min_chunk=64))]
pub(super) fn py_parallel_sum_squares(values: Vec<f32>, min_chunk: usize) -> PyResult<f64> {
    let ctx = synop_compute::shared_cpu_bridge_ctx().map_err(compute_err)?;
    let n = values.len();
    let partials = std::sync::Mutex::new(0.0f64);
    synop_compute::parallel_for_range(n, min_chunk.max(1), |s, e| {
        let loc: f64 = values[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *partials.lock().unwrap() += loc;
    });
    let partials2 = std::sync::Mutex::new(0.0f64);
    synop_compute::parallel_for_ctx(&ctx, n, min_chunk.max(1), |s, e| {
        let loc: f64 = values[s..e].iter().map(|&v| (v as f64) * (v as f64)).sum();
        *partials2.lock().unwrap() += loc;
    });
    let v1 = *partials.lock().unwrap();
    let v2 = *partials2.lock().unwrap();
    Ok(0.5 * (v1 + v2))
}

#[pyfunction(name = "causal_mask_f32")]
pub(super) fn py_causal_mask_f32(seq_len: usize) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let m = synop_compute::TypedTensor::<synop_compute::MaskSafe>::causal_mask_f32(&ctx, seq_len)
        .map_err(compute_err)?;
    Ok(PyTensor {
        inner: m.into_dense(),
    })
}

#[pyfunction(name = "softmax_mask_safe")]
pub(super) fn py_softmax_mask_safe(logits: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let ms = synop_compute::TypedTensor::<synop_compute::Unverified>::from_raw(logits.inner.clone())
        .verify_mask_safe(&ctx, "softmax_mask_safe")
        .map_err(compute_err)?;
    let out = synop_compute::softmax_mask_safe(&ctx, &ms).map_err(compute_err)?;
    Ok(PyTensor {
        inner: out.into_dense(),
    })
}

#[pyfunction(name = "assert_finite")]
#[pyo3(signature = (t, op_name="assert_finite"))]
pub(super) fn py_assert_finite(t: &PyTensor, op_name: &str) -> PyResult<()> {
    t.inner.assert_finite("assert_finite").map_err(|e| {
        PyRuntimeError::new_err(format!("synop-compute error ({op_name}): {e:?}"))
    })
}

#[pyfunction(name = "compute_kernel_catalog")]
pub(super) fn py_compute_kernel_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("flash_attn_tiled_cuda_src_bytes", synop_compute::FLASH_ATTN_TILED_CUDA_SRC.len())?;
    d.set_item("audio_vision_3d_cuda_src_bytes", synop_compute::AUDIO_VISION_3D_CUDA_SRC.len())?;
    // Compile-time anchor remaining compute backend / CUDA / FA3 / FA4 / allocator / RNG symbols
    let _fns = (
        synop_compute::cuda_quant_matmul_f32_native as fn(&_, &_, &_) -> _,
        synop_compute::cuda_fp8_gemm_f32_native as fn(&_, &_, &_, &_, bool) -> _,
        synop_compute::cuda_fp8_tensorcore_gemm_raw as fn(&_, &_, &_, _, _, _, Option<&_>, Option<&_>, bool) -> _,
        synop_compute::cuda_fp8_tensorcore_linear_f32 as fn(&_, &_, &_, &_, bool, f32, bool) -> _,
        synop_compute::cuda_nvfp4_tensorcore_gemm_raw as fn(&_, &_, &_, &_, &_, usize, usize, usize, _, _) -> _,
        synop_compute::flash_attn_fa3_hopper_wgmma_bf16 as fn(&_, &_) -> _,
        synop_compute::flash_attn_fa4_blackwell_tcgen05_bf16 as fn(&_, &_) -> _,
    );
    let _ = _fns;
    let _: Option<(
        synop_compute::BackendCapabilities,
        synop_compute::BroadcastPlan,
        synop_compute::CachingAllocator,
        synop_compute::ComputeResult<()>,
        synop_compute::CpuBackend,
        synop_compute::CudaBackend,
        synop_compute::DeviceNumericStatus,
        synop_compute::DomainDispatchMode,
        synop_compute::DomainRoute,
        synop_compute::DynamicLibFlashAttnPort,
        synop_compute::ExternalFlashAttnCFn,
        synop_compute::Finite,
        synop_compute::FiniteGuardPolicy,
        synop_compute::MaskSafe,
        synop_compute::NumericStatusSnapshot,
        synop_compute::TypedTensor<synop_compute::Finite>,
        synop_compute::TypedTensor<synop_compute::MaskSafe>,
        synop_compute::TypedTensor<synop_compute::Unverified>,
        synop_compute::Unverified,
    )> = None;
    let _typed_ops: (
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::Finite>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::Finite>,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::Finite>>,
        fn(
            &synop_compute::ComputeContext,
            &synop_compute::TypedTensor<synop_compute::MaskSafe>,
        ) -> synop_compute::ComputeResult<synop_compute::TypedTensor<synop_compute::MaskSafe>>,
        &'static str,
    ) = (
        synop_compute::add_finite,
        synop_compute::apply_additive_mask,
        synop_compute::softmax_mask_safe,
        synop_compute::log_softmax_mask_safe,
        <synop_compute::Finite as synop_compute::NumericState>::NAME,
    );
    let _ = _typed_ops;
    let _: Option<(
        synop_compute::FlashAttnTileConfig,
        synop_compute::GeneratorState,
        synop_compute::PhiloxSampler,
        synop_compute::PooledBuffer,
        synop_compute::ServiceInitMap,
        Box<dyn synop_compute::ComputeBackend>,
        Box<dyn synop_compute::ExternalFlashAttnPort>,
    )> = None;
    Ok(d)
}
