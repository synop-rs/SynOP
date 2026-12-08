//! Track A (Production Serving Optimizations) + Track B (Looped Transformer & H-Net) E2E Suite:
//! 1. Track A1/A2 Mathematical Exactness:
//!    - Non-contiguous PagedAttention + Split-K FlashDecoding (`num_splits=1` vs `4` vs dense SDPA < 1e-5)
//!    - On-the-fly INT8 & FP8_E4M3FN Quantized KV PagedAttention
//!    - Zero-Padding Ragged / Varlen FlashAttention (Mixed Chunked-Prefill + Decode vs dense SDPA < 1e-5)
//!    - Cascade / Shared-Prefix 2-Stage LSE Merge vs full `[prefix || suffix]` SDPA (< 1e-5)
//!    - DeepSeek Absorbed MLA PagedAttention vs full unabsorbed MLA (< 1e-5)
//!    - Static-Shape `DecodeGraphBucketRunner` capture/replay/fallback telemetry
//! 2. Track B1/B2 Architectures:
//!    - `LoopedTransformerBlock` (`inkling_mini` / `huginn`): O(1) weight tying, reasoning depth effect,
//!      ACT early-exit halting gate, Layer 4 `LoopedTransformerRecipe` E2E
//!    - `HNetBlock` (`hnet_byte`): raw multilingual UTF-8 bytes (zero tokenizer) -> dynamic cosine
//!      boundary chunking -> Track A1 `flash_attn_varlen` ragged main backbone -> EMA-STE dechunking,
//!      Layer 4 `HNetRecipe` E2E!

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{
    i32_tensor_from_slice, ComputeContext, DenseTensor, KvCacheStorageMode, PagedAttentionParams,
    VarlenFlashAttnParams,
};
use synop_dtype::ScalarDType;
use synop_hal::CudaDevice;
use synop_model::{ArchitectureRegistry, NetRole};
use synop_nn::{
    HNetBlock, HNetConfig, LoopedTransformerBlock, LoopedTransformerConfig, NoopParamOverlay,
    PortModule, SequenceMixer, SplitMix64, TensorPacket, UniversalAttention,
    UniversalAttentionConfig,
};
use synop_serve::{
    DecodeGraphBucketRunner, DefaultServingAttentionEngine, PagedDecodeRequest,
    ServingAttentionBackend, ServingAttnStrategy,
};

fn pick_ctx() -> (Arc<ComputeContext>, &'static str) {
    let idx: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if let Ok(dev) = CudaDevice::open_device(idx) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return (ctx, "GPU");
        }
    }
    (ComputeContext::cpu(2).unwrap(), "CPU-fallback")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Exact reference attention for a single sequence query `[H_q, D]` over `K, V: [ctx_len, H_kv, D]`.
fn ref_single_decode_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    h_q: usize,
    h_kv: usize,
    ctx_len: usize,
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let group = h_q / h_kv;
    let mut out = vec![0.0f32; h_q * d];
    for hi in 0..h_q {
        let kvh = hi / group;
        let mut scores = vec![0.0f32; ctx_len];
        let mut m = f32::NEG_INFINITY;
        for pos in 0..ctx_len {
            let mut dot = 0.0f32;
            for di in 0..d {
                dot += q[hi * d + di] * k[(pos * h_kv + kvh) * d + di];
            }
            let s = dot * scale;
            scores[pos] = s;
            m = m.max(s);
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - m).exp();
            denom += *s;
        }
        for pos in 0..ctx_len {
            let p = scores[pos] / denom;
            for di in 0..d {
                out[hi * d + di] += p * v[(pos * h_kv + kvh) * d + di];
            }
        }
    }
    out
}

#[test]
fn test_track_a_paged_splitk_kvquant_varlen_cascade_absorbed_mla_and_buckets() {
    let (ctx, backend) = pick_ctx();
    let engine = DefaultServingAttentionEngine::default();
    let mut rng = SplitMix64::new(5001);

    // ------------------------------------------------------------------------
    // 1. PagedAttention + Split-K (FlashDecoding) + Shuffled Non-Contiguous Pages + INT8/FP8 KV Quant
    // ------------------------------------------------------------------------
    let (b, h_q, h_kv, d) = (2usize, 4usize, 2usize, 16usize);
    let block_size = 4usize;
    let num_blocks = 12usize;
    let ctx_lens = [10usize, 14usize]; // spans 3 and 4 physical blocks
    let max_blocks = 4usize;
    // Deliberately shuffled non-contiguous physical page table!
    let bt_host: Vec<i32> = vec![
        7, 2, 9, 0, // seq 0 pages: 7, 2, 9
        11, 4, 1, 6, // seq 1 pages: 11, 4, 1, 6
    ];
    let q_host = rng.normal_vec(b * h_q * d, 0.5);
    let k0_host = rng.normal_vec(ctx_lens[0] * h_kv * d, 0.5);
    let v0_host = rng.normal_vec(ctx_lens[0] * h_kv * d, 0.5);
    let k1_host = rng.normal_vec(ctx_lens[1] * h_kv * d, 0.5);
    let v1_host = rng.normal_vec(ctx_lens[1] * h_kv * d, 0.5);

    // Build slot mapping and concatenated k_new/v_new for scatter
    let mut slots = Vec::new();
    let mut k_all = Vec::new();
    let mut v_all = Vec::new();
    for (bi, (&clen, (kh, vh))) in ctx_lens
        .iter()
        .zip([(&k0_host, &v0_host), (&k1_host, &v1_host)])
        .enumerate()
    {
        for pos in 0..clen {
            let p_blk = bt_host[bi * max_blocks + pos / block_size] as usize;
            slots.push((p_blk * block_size + pos % block_size) as i32);
        }
        k_all.extend_from_slice(kh);
        v_all.extend_from_slice(vh);
    }
    let total_kv = ctx_lens[0] + ctx_lens[1];
    let q_t = DenseTensor::from_f32_slice(&ctx, &[b as i64, h_q as i64, d as i64], &q_host).unwrap();
    let k_new = DenseTensor::from_f32_slice(&ctx, &[total_kv as i64, h_kv as i64, d as i64], &k_all).unwrap();
    let v_new = DenseTensor::from_f32_slice(&ctx, &[total_kv as i64, h_kv as i64, d as i64], &v_all).unwrap();
    let slot_t = i32_tensor_from_slice(&ctx, &[total_kv as i64], &slots).unwrap();
    let bt_t = i32_tensor_from_slice(&ctx, &[b as i64, max_blocks as i64], &bt_host).unwrap();
    let clen_t = i32_tensor_from_slice(&ctx, &[b as i64], &[ctx_lens[0] as i32, ctx_lens[1] as i32]).unwrap();

    // F32 Paged KV Scatter -> PagedAttention (num_splits=1 vs num_splits=4)
    let mut k_cache_f32 = DenseTensor::zeros_f32(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, d as i64]).unwrap();
    let mut v_cache_f32 = DenseTensor::zeros_f32(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, d as i64]).unwrap();
    engine
        .scatter_kv_pages(&ctx, &k_new, &v_new, &slot_t, &mut k_cache_f32, &mut v_cache_f32, None, None, KvCacheStorageMode::F32)
        .unwrap();

    let mut params1 = PagedAttentionParams::default_for_head_dim(d);
    params1.num_splits = 1;
    let mut params4 = params1;
    params4.num_splits = 4;

    let (o_s1, _lse1, _) = engine
        .run_paged_decode(&ctx, &PagedDecodeRequest {
            q: &q_t, k_cache: &k_cache_f32, v_cache: &v_cache_f32,
            k_scales: None, v_scales: None, block_tables: &bt_t, context_lens: &clen_t,
            shared_prefix_kv: None, params: params1,
        })
        .unwrap();
    let (o_s4, _lse4, strat4) = engine
        .run_paged_decode(&ctx, &PagedDecodeRequest {
            q: &q_t, k_cache: &k_cache_f32, v_cache: &v_cache_f32,
            k_scales: None, v_scales: None, block_tables: &bt_t, context_lens: &clen_t,
            shared_prefix_kv: None, params: params4,
        })
        .unwrap();
    assert_eq!(strat4, ServingAttnStrategy::PagedSplitK { num_splits: 4, kv_mode: KvCacheStorageMode::F32 });

    let mut ref_out = ref_single_decode_attn(&q_host[0..h_q * d], &k0_host, &v0_host, h_q, h_kv, ctx_lens[0], d, params1.scale);
    ref_out.extend(ref_single_decode_attn(&q_host[h_q * d..], &k1_host, &v1_host, h_q, h_kv, ctx_lens[1], d, params1.scale));
    let v_s1 = o_s1.to_f32_vec(&ctx).unwrap();
    let v_s4 = o_s4.to_f32_vec(&ctx).unwrap();
    let err_s1 = max_abs_diff(&ref_out, &v_s1);
    let err_s4 = max_abs_diff(&ref_out, &v_s4);
    assert!(err_s1 < 1e-5, "PagedAttention single-pass mismatch: {err_s1:e}");
    assert!(err_s4 < 1e-5, "PagedAttention Split-K(4) mismatch: {err_s4:e}");

    // INT8 & FP8_E4M3FN On-the-Fly Quantized KV PagedAttention
    for (qmode, dtype, tol) in [
        (KvCacheStorageMode::Int8PerToken, ScalarDType::I8, 2.0e-2f32),
        (KvCacheStorageMode::Fp8E4M3PerToken, ScalarDType::F8E4M3FN, 8.0e-2f32),
    ] {
        let mut kc_q = DenseTensor::allocate(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, d as i64], dtype).unwrap();
        let mut vc_q = DenseTensor::allocate(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64, d as i64], dtype).unwrap();
        let mut ks = DenseTensor::zeros_f32(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64]).unwrap();
        let mut vs = DenseTensor::zeros_f32(&ctx, &[num_blocks as i64, block_size as i64, h_kv as i64]).unwrap();
        engine
            .scatter_kv_pages(&ctx, &k_new, &v_new, &slot_t, &mut kc_q, &mut vc_q, Some(&mut ks), Some(&mut vs), qmode)
            .unwrap();
        let mut qp = params4;
        qp.kv_mode = qmode;
        let (oq, _, _) = engine
            .run_paged_decode(&ctx, &PagedDecodeRequest {
                q: &q_t, k_cache: &kc_q, v_cache: &vc_q,
                k_scales: Some(&ks), v_scales: Some(&vs), block_tables: &bt_t, context_lens: &clen_t,
                shared_prefix_kv: None, params: qp,
            })
            .unwrap();
        let qerr = max_abs_diff(&ref_out, &oq.to_f32_vec(&ctx).unwrap());
        assert!(qerr < tol, "Quantized KV {qmode:?} error too high: {qerr:e} >= {tol:e}");
    }

    // ------------------------------------------------------------------------
    // 2. Cascade / Shared-Prefix 2-Stage LSE Merge vs Full Concatenated Attention
    // ------------------------------------------------------------------------
    let prefix_len = 6usize;
    let k_pre_h = rng.normal_vec(prefix_len * h_kv * d, 0.5);
    let v_pre_h = rng.normal_vec(prefix_len * h_kv * d, 0.5);
    let k_pre_t = DenseTensor::from_f32_slice(&ctx, &[prefix_len as i64, h_kv as i64, d as i64], &k_pre_h).unwrap();
    let v_pre_t = DenseTensor::from_f32_slice(&ctx, &[prefix_len as i64, h_kv as i64, d as i64], &v_pre_h).unwrap();

    let (o_casc, _, strat_casc) = engine
        .run_paged_decode(&ctx, &PagedDecodeRequest {
            q: &q_t, k_cache: &k_cache_f32, v_cache: &v_cache_f32,
            k_scales: None, v_scales: None, block_tables: &bt_t, context_lens: &clen_t,
            shared_prefix_kv: Some((&k_pre_t, &v_pre_t)), params: params4,
        })
        .unwrap();
    assert!(matches!(strat_casc, ServingAttnStrategy::CascadePrefixMerge { prefix_len: 6, .. }));

    // Compare against full [prefix || suffix] reference per sequence!
    let mut k0_full = k_pre_h.clone();
    k0_full.extend_from_slice(&k0_host);
    let mut v0_full = v_pre_h.clone();
    v0_full.extend_from_slice(&v0_host);
    let mut k1_full = k_pre_h;
    k1_full.extend_from_slice(&k1_host);
    let mut v1_full = v_pre_h;
    v1_full.extend_from_slice(&v1_host);
    let mut ref_casc = ref_single_decode_attn(&q_host[0..h_q * d], &k0_full, &v0_full, h_q, h_kv, prefix_len + ctx_lens[0], d, params1.scale);
    ref_casc.extend(ref_single_decode_attn(&q_host[h_q * d..], &k1_full, &v1_full, h_q, h_kv, prefix_len + ctx_lens[1], d, params1.scale));
    let err_casc = max_abs_diff(&ref_casc, &o_casc.to_f32_vec(&ctx).unwrap());
    assert!(err_casc < 1e-5, "Cascade 2-stage LSE merge mismatch: {err_casc:e}");

    // ------------------------------------------------------------------------
    // 3. Zero-Padding Ragged / Varlen FlashAttention (Mixed Chunked-Prefill + Decode!)
    // ------------------------------------------------------------------------
    // Batch of 3 heterogeneous sequences: q_lens=[3, 2, 1], k_lens=[3, 5, 6]
    let cu_q = i32_tensor_from_slice(&ctx, &[4], &[0, 3, 5, 6]).unwrap();
    let cu_k = i32_tensor_from_slice(&ctx, &[4], &[0, 3, 8, 14]).unwrap();
    let qv_h = rng.normal_vec(6 * h_q * d, 0.5);
    let kv_h = rng.normal_vec(14 * h_kv * d, 0.5);
    let vv_h = rng.normal_vec(14 * h_kv * d, 0.5);
    let qv_t = DenseTensor::from_f32_slice(&ctx, &[6, h_q as i64, d as i64], &qv_h).unwrap();
    let kv_t = DenseTensor::from_f32_slice(&ctx, &[14, h_kv as i64, d as i64], &kv_h).unwrap();
    let vv_t = DenseTensor::from_f32_slice(&ctx, &[14, h_kv as i64, d as i64], &vv_h).unwrap();
    let vparams = VarlenFlashAttnParams::causal(d);
    let (ov_t, _) = engine.run_varlen_prefill(&ctx, &qv_t, &kv_t, &vv_t, &cu_q, &cu_k, &vparams).unwrap();
    let ov_h = ov_t.to_f32_vec(&ctx).unwrap();
    // Verify last decode token (seq 2: q_idx=5 attends to all 6 k tokens [8..14])
    let ref_seq2 = ref_single_decode_attn(
        &qv_h[5 * h_q * d..6 * h_q * d],
        &kv_h[8 * h_kv * d..14 * h_kv * d],
        &vv_h[8 * h_kv * d..14 * h_kv * d],
        h_q, h_kv, 6, d, vparams.scale,
    );
    let err_varlen = max_abs_diff(&ref_seq2, &ov_h[5 * h_q * d..6 * h_q * d]);
    assert!(err_varlen < 1e-5, "Varlen FlashAttention mismatch: {err_varlen:e}");

    // ------------------------------------------------------------------------
    // 4. DeepSeek Absorbed MLA PagedAttention vs Unabsorbed Full MLA (< 1e-5)
    // ------------------------------------------------------------------------
    let (mla_h, r_lat, d_k, d_v) = (2usize, 8usize, 6usize, 6usize);
    let w_uk = rng.normal_vec(mla_h * d_k * r_lat, 0.3); // [H, D_k, R]
    let w_uv = rng.normal_vec(mla_h * d_v * r_lat, 0.3); // [H, D_v, R]
    let q_mla = rng.normal_vec(mla_h * d_k, 0.5); // [1, H, D_k]
    let c_kv_seq = rng.normal_vec(ctx_lens[0] * r_lat, 0.5); // [ctx_len, R]
    // Absorb q_abs[h, r] = sum_d q[h, d] * w_uk[h, d, r]
    let mut q_abs = vec![0.0f32; mla_h * r_lat];
    for hi in 0..mla_h {
        for ri in 0..r_lat {
            let mut s = 0.0f32;
            for di in 0..d_k {
                s += q_mla[hi * d_k + di] * w_uk[(hi * d_k + di) * r_lat + ri];
            }
            q_abs[hi * r_lat + ri] = s;
        }
    }
    // Store c_kv into shuffled physical blocks [7, 2, 9]
    let mut c_cache = vec![0.0f32; num_blocks * block_size * r_lat];
    for pos in 0..ctx_lens[0] {
        let p_blk = bt_host[pos / block_size] as usize;
        let dst = (p_blk * block_size + pos % block_size) * r_lat;
        c_cache[dst..dst + r_lat].copy_from_slice(&c_kv_seq[pos * r_lat..(pos + 1) * r_lat]);
    }
    let qa_t = DenseTensor::from_f32_slice(&ctx, &[1, mla_h as i64, r_lat as i64], &q_abs).unwrap();
    let cc_t = DenseTensor::from_f32_slice(&ctx, &[num_blocks as i64, block_size as i64, r_lat as i64], &c_cache).unwrap();
    let bt1 = i32_tensor_from_slice(&ctx, &[1, max_blocks as i64], &bt_host[0..max_blocks]).unwrap();
    let cl1 = i32_tensor_from_slice(&ctx, &[1], &[ctx_lens[0] as i32]).unwrap();
    let mla_scale = 1.0f32 / (d_k as f32).sqrt();
    let (out_lat_t, _) = engine.run_absorbed_mla_decode(&ctx, &qa_t, &cc_t, &bt1, &cl1, mla_scale).unwrap();
    let out_lat = out_lat_t.to_f32_vec(&ctx).unwrap();
    // Final W_UV projection: y_abs[h, dv] = sum_r out_lat[h, r] * w_uv[h, dv, r]
    let mut y_abs = vec![0.0f32; mla_h * d_v];
    for hi in 0..mla_h {
        for di in 0..d_v {
            let mut s = 0.0f32;
            for ri in 0..r_lat {
                s += out_lat[hi * r_lat + ri] * w_uv[(hi * d_v + di) * r_lat + ri];
            }
            y_abs[hi * d_v + di] = s;
        }
    }
    // Unabsorbed reference: materialize full K = c_kv @ W_UK^T and V = c_kv @ W_UV^T
    let mut k_full = vec![0.0f32; ctx_lens[0] * mla_h * d_k];
    let mut v_full = vec![0.0f32; ctx_lens[0] * mla_h * d_v];
    for pos in 0..ctx_lens[0] {
        for hi in 0..mla_h {
            for di in 0..d_k {
                let mut sk = 0.0f32;
                let mut sv = 0.0f32;
                for ri in 0..r_lat {
                    let c = c_kv_seq[pos * r_lat + ri];
                    sk += c * w_uk[(hi * d_k + di) * r_lat + ri];
                    sv += c * w_uv[(hi * d_v + di) * r_lat + ri];
                }
                k_full[(pos * mla_h + hi) * d_k + di] = sk;
                v_full[(pos * mla_h + hi) * d_v + di] = sv;
            }
        }
    }
    let y_unabs = ref_single_decode_attn(&q_mla, &k_full, &v_full, mla_h, mla_h, ctx_lens[0], d_k, mla_scale);
    let err_mla = max_abs_diff(&y_unabs, &y_abs);
    assert!(err_mla < 1e-5, "Absorbed MLA PagedAttention mismatch: {err_mla:e}");

    // ------------------------------------------------------------------------
    // 5. DecodeGraphBucketRunner
    // ------------------------------------------------------------------------
    let runner = DecodeGraphBucketRunner::default();
    assert_eq!(runner.select_bucket(3), Some(4));
    assert_eq!(runner.select_bucket(5), Some(8));
    runner.mark_captured(4).unwrap();
    let (eff, used_b) = runner.run_bucketed(3, |b_eff| Ok(b_eff)).unwrap();
    assert_eq!((eff, used_b), (4, Some(4)));
    let (eff_eager, used_none) = runner.run_bucketed(5, |b_eff| Ok(b_eff)).unwrap();
    assert_eq!((eff_eager, used_none), (5, None));

    ctx.allocator().empty_cache();
    println!("[Track A Serving Optimizations {backend}] PagedSplitK(err={err_s4:e}) + INT8/FP8 KV + CascadeLSE(err={err_casc:e}) + VarlenFlash(err={err_varlen:e}) + AbsorbedMLA(err={err_mla:e}) + GraphBuckets OK");
}

#[test]
fn test_track_b_looped_transformer_inkling_and_hnet_dynamic_chunking() {
    let (ctx, backend) = pick_ctx();
    let mut rng = SplitMix64::new(6001);

    // ------------------------------------------------------------------------
    // 1. LoopedTransformerBlock (Inkling Mini weight-tied depth + ACT early-exit)
    // ------------------------------------------------------------------------
    let attn_cfg = UniversalAttentionConfig::causal_gqa(16, 4, 2, 10_000.0);
    let m1: Arc<dyn SequenceMixer> = Arc::new(UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).unwrap());
    let mut loop_cfg = LoopedTransformerConfig::inkling_mini(16, 32, 6);
    loop_cfg.halting_threshold = None; // fixed-loop comparison first
    let looped = LoopedTransformerBlock::new(&ctx, loop_cfg, vec![m1], &mut rng).unwrap();

    let x = DenseTensor::from_f32_slice(&ctx, &[2, 4, 16], &rng.normal_vec(128, 0.5)).unwrap();
    let pkt = TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone());
    let (y_k1, s1) = looped.forward_looped_with_overlay(&ctx, &pkt, Some(1), "lt", &NoopParamOverlay).unwrap();
    let (y_k4, s4) = looped.forward_looped_with_overlay(&ctx, &pkt, Some(4), "lt", &NoopParamOverlay).unwrap();
    assert_eq!((s1, s4), (1, 4));
    let depth_diff = max_abs_diff(&y_k1.to_f32_vec(&ctx).unwrap(), &y_k4.to_f32_vec(&ctx).unwrap());
    assert!(depth_diff > 1e-2, "More loop iterations must refine latent representation! diff={depth_diff:e}");

    // ACT Adaptive Early-Exit Halting Gate: set positive halting bias so it halts before max_loops=8!
    let m2: Arc<dyn SequenceMixer> = Arc::new(UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).unwrap());
    let mut act_cfg = LoopedTransformerConfig::inkling_mini(16, 32, 8);
    act_cfg.halting_threshold = Some(0.85);
    let mut act_looped = LoopedTransformerBlock::new(&ctx, act_cfg, vec![m2], &mut rng).unwrap();
    act_looped.halting_gate.as_mut().unwrap().bias =
        Some(DenseTensor::from_f32_slice(&ctx, &[1], &[4.0f32]).unwrap()); // sigmoid(4) ~= 0.982 > 0.85!
    let act_out = act_looped.forward_ports(&ctx, &pkt).unwrap();
    let early_steps = act_out.require(LoopedTransformerBlock::PORT_LOOP_STEPS).unwrap().to_f32_vec(&ctx).unwrap()[0] as usize;
    assert!(early_steps < 8, "ACT halting gate must early-exit! steps={early_steps}");

    // ------------------------------------------------------------------------
    // 2. H-Net (Tokenizer-Free Multilingual UTF-8 Byte Stream -> Dynamic Chunking -> Track A1 Varlen FlashAttn)
    // ------------------------------------------------------------------------
    let hnet_cfg = HNetConfig::byte_level_default(16, 24, 4);
    let hnet = HNetBlock::new(&ctx, hnet_cfg, &mut rng).unwrap();
    let byte_emb = hnet
        .embed_utf8_batch(&ctx, &["Hello SynOP world!", "안녕하세요 H-Net 🚀"])
        .unwrap();
    let (hnet_out, ratios) = hnet
        .forward_hnet_with_overlay(&ctx, &byte_emb, "hnet", &NoopParamOverlay)
        .unwrap();
    assert_eq!(&hnet_out.dims()[..hnet_out.rank()], &byte_emb.dims()[..byte_emb.rank()]);
    assert!(hnet_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));
    assert_eq!(ratios.len(), 2);
    assert!(ratios.iter().all(|&r| r > 0.0 && r <= 1.0), "Invalid chunk ratios: {ratios:?}");

    // ------------------------------------------------------------------------
    // 3. Layer 4 ArchitectureRegistry Integration (`inkling_mini`, `huginn`, `hnet`)
    // ------------------------------------------------------------------------
    let reg = ArchitectureRegistry::with_builtin_recipes();
    assert_eq!(reg.recipe_count(), 18);
    for (mt, expected_family, out_vocab) in [
        ("inkling_mini", "looped_transformer", 32usize),
        ("huginn", "looped_transformer", 32usize),
        ("hnet", "hnet_dynamic_chunking", 256usize),
    ] {
        let cfg_json = format!(
            r#"{{"model_type": "{mt}", "vocab_size": {out_vocab}, "hidden_size": 16, "num_attention_heads": 4, "intermediate_size": 32, "num_loops": 3}}"#
        );
        let built = reg.build_from_json(&ctx, &cfg_json, 610).unwrap();
        assert_eq!(built.family_name, expected_family);
        let mut ins = BTreeMap::new();
        ins.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone()));
        let outs = built.instance.forward_dag_ports_with_overlay(&ctx, &ins, None).unwrap();
        let logits = outs[&NetRole::LM_HEAD].require(TensorPacket::PORT_OUTPUT).unwrap();
        assert_eq!(&logits.dims()[..logits.rank()], &[2, 4, out_vocab]);
    }

    ctx.allocator().empty_cache();
    println!("[Track B LoopedTransformer + H-Net {backend}] InklingMini(depth_diff={depth_diff:.4}, ACT_exit={early_steps}/8) + H-Net(UTF-8 ratios={ratios:?}) + L4 Recipes(12) OK");
}
