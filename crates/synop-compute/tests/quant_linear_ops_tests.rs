//! Layer 1 verification tests for unified quantized block linear ops (`Q4_0`, `Q8_0`,
//! `Q4_K`, `Q6_K`, canonical `Group-INT4` + AWQ/GPTQ repackers), fast FP8 scaled linear
//! (`E4M3FN` / `E5M2`), and fused decode micro-ops (`fused_residual_rmsnorm`, `fused_silu_mul`).

use synop_compute::kernels::fused_decode_cuda::FUSED_DECODE_CUDA_SRC;
use synop_compute::kernels::quant_linear_cuda::QUANT_LINEAR_CUDA_SRC;
use synop_compute::{
    add, dequantize_gguf_blocks, fp8_scaled_linear, fused_residual_rmsnorm, fused_silu_mul,
    pack_gguf_q4_0, pack_gguf_q4_k, pack_gguf_q6_k, pack_gguf_q8_0, pack_group_int4_weights,
    pack_group_int4_weights_symmetric, quantize_weight_to_fp8_e4m3, quantize_weight_to_fp8_e5m2,
    quantized_linear_gguf, quantized_linear_group_int4, repack_awq_k_major_to_n_major,
    repack_gptq_col_packed_to_n_major, repack_group_int4_to_canonical, rmsnorm, swiglu,
    ComputeContext, DenseTensor, GgufQuantFormat, GroupInt4Layout,
};
use synop_dtype::{AwqInt4Codec, GptqInt4Codec, QuantScheme, ScalarDType};

fn pseudo_gaussian(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u1 = (((s >> 11) as f64) / ((1u64 << 53) as f64)).clamp(1e-7, 1.0 - 1e-7);
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u2 = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        })
        .collect()
}

fn dense_linear_ref(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += (x[r * k + j] as f64) * (w[c * k + j] as f64);
            }
            if let Some(b) = bias {
                acc += b[c] as f64;
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_gguf_all_formats_pack_dequant_and_linear() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (n, k) = (64usize, 512usize);
    let w_data = pseudo_gaussian(n * k, 101);
    let bias_data = pseudo_gaussian(n, 202);
    let w_t = DenseTensor::from_f32_slice(&ctx, &[n as i64, k as i64], &w_data).unwrap();
    let bias_t = DenseTensor::from_f32_slice(&ctx, &[n as i64], &bias_data).unwrap();

    let cases: &[(QuantScheme, usize, usize, f64, &str)] = &[
        (QuantScheme::GgufQ4_0, 32, 18, 0.995, "Q4_0"),
        (QuantScheme::GgufQ8_0, 32, 34, 0.999, "Q8_0"),
        (QuantScheme::GgufQ4_K, 256, 144, 0.995, "Q4_K"),
        (QuantScheme::GgufQ6_K, 256, 210, 0.999, "Q6_K"),
    ];

    for &(scheme, blk_e, blk_b, min_cos, label) in cases {
        let fmt = GgufQuantFormat::from_quant_scheme(scheme).unwrap();
        assert_eq!(fmt.block_elems(), blk_e);
        assert_eq!(fmt.block_bytes(), blk_b);

        let packed = match scheme {
            QuantScheme::GgufQ4_0 => pack_gguf_q4_0(&ctx, &w_t).unwrap(),
            QuantScheme::GgufQ8_0 => pack_gguf_q8_0(&ctx, &w_t).unwrap(),
            QuantScheme::GgufQ4_K => pack_gguf_q4_k(&ctx, &w_t).unwrap(),
            QuantScheme::GgufQ6_K => pack_gguf_q6_k(&ctx, &w_t).unwrap(),
            _ => unreachable!(),
        };

        let expected_row_bytes = (k / blk_e) * blk_b;
        assert_eq!(packed.dtype(), ScalarDType::U8);
        assert_eq!(packed.dims()[..2], [n, expected_row_bytes]);
        assert_eq!(packed.numel(), n * expected_row_bytes);

        let deq_t = dequantize_gguf_blocks(&ctx, &packed, n, k, scheme).unwrap();
        let deq_vec = deq_t.to_f32_vec(&ctx).unwrap();
        let w_cos = cosine_sim(&w_data, &deq_vec);
        assert!(
            w_cos > min_cos,
            "{label} weight dequant cosine {w_cos:.6} <= {min_cos}"
        );

        // Test 2D M=1 (decode), 2D M=7 (batched), and 3D [2, 5, K], with and without bias.
        let shape_cases: &[(&[i64], usize, bool, bool)] = &[
            (&[1, k as i64], 1, false, false),
            (&[7, k as i64], 7, true, false),
            (&[2, 5, k as i64], 10, true, true),
        ];

        for &(dims, m, use_bias, use_flat_weights) in shape_cases {
            let x_data = pseudo_gaussian(m * k, 300 + m as u64);
            let x_t = DenseTensor::from_f32_slice(&ctx, dims, &x_data).unwrap();
            let w_input = if use_flat_weights {
                packed.reshape(&[(n * expected_row_bytes) as i64]).unwrap()
            } else {
                packed.clone()
            };
            let b_opt = if use_bias { Some(&bias_t) } else { None };
            let b_slice = if use_bias { Some(bias_data.as_slice()) } else { None };

            let y_t = quantized_linear_gguf(&ctx, &x_t, &w_input, n, k, scheme, b_opt).unwrap();
            let y_vec = y_t.to_f32_vec(&ctx).unwrap();

            let expected_dims: Vec<usize> = dims[..dims.len() - 1]
                .iter()
                .map(|&d| d as usize)
                .chain(std::iter::once(n))
                .collect();
            assert_eq!(&y_t.dims()[..y_t.rank()], expected_dims.as_slice());

            // Exact parity with dense matmul against dequantized blocks
            let deq_ref = dense_linear_ref(&x_data, &deq_vec, b_slice, m, n, k);
            let parity_err = max_abs_err(&y_vec, &deq_ref);
            assert!(
                parity_err < 1e-3,
                "{label} (M={m}, bias={use_bias}) parity err {parity_err} >= 1e-3"
            );

            // Accuracy vs original unquantized FP32 reference
            let dense_ref = dense_linear_ref(&x_data, &w_data, b_slice, m, n, k);
            let cos = cosine_sim(&y_vec, &dense_ref);
            println!(
                "[GGUF {label}] M={m:2} bias={use_bias:<5} flat={use_flat_weights:<5} row_bytes={expected_row_bytes:3} w_cos={w_cos:.6} y_cos={cos:.6} deq_parity_err={parity_err:.2e}"
            );
            assert!(
                cos > min_cos,
                "{label} (M={m}, bias={use_bias}) cosine {cos:.6} <= {min_cos}"
            );
        }
    }

    // BF16 activation round-trip check on Q8_0
    let packed_q8 = pack_gguf_q8_0(&ctx, &w_t).unwrap();
    let x_data = pseudo_gaussian(3 * k, 404);
    let x_f32 = DenseTensor::from_f32_slice(&ctx, &[3, k as i64], &x_data).unwrap();
    let x_bf16 = x_f32.cast(&ctx, ScalarDType::BF16).unwrap();
    let y_bf16 = quantized_linear_gguf(
        &ctx,
        &x_bf16,
        &packed_q8,
        n,
        k,
        QuantScheme::GgufQ8_0,
        Some(&bias_t),
    )
    .unwrap();
    assert_eq!(y_bf16.dtype(), ScalarDType::BF16);
    let y_bf16_f32 = y_bf16.to_f32_vec(&ctx).unwrap();
    let ref_bf16 = dense_linear_ref(&x_data, &w_data, Some(&bias_data), 3, n, k);
    let cos_bf16 = cosine_sim(&y_bf16_f32, &ref_bf16);
    println!("[GGUF Q8_0 BF16] y_cos={cos_bf16:.6}");
    assert!(cos_bf16 > 0.999);
}

fn pseudo_uniform(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
            (2.0 * u - 1.0) as f32
        })
        .collect()
}

fn dequant_canonical_group_int4(
    qw: &[u32],
    scales: &[f32],
    qzeros: Option<&[u32]>,
    n: usize,
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    let words_per_row = k / 8;
    let num_groups = k / group_size;
    let qz_words = num_groups.div_ceil(8);
    let mut w = vec![0.0f32; n * k];
    for row in 0..n {
        for col in 0..k {
            let word = qw[row * words_per_row + (col / 8)];
            let q = ((word >> ((col % 8) * 4)) & 0x0F) as f32;
            let g = col / group_size;
            let zp = match qzeros {
                Some(qz) => ((qz[row * qz_words + (g / 8)] >> ((g % 8) * 4)) & 0x0F) as f32,
                None => 8.0f32,
            };
            w[row * k + col] = (q - zp) * scales[row * num_groups + g];
        }
    }
    w
}

#[test]
fn test_group_int4_asymmetric_symmetric_and_repackers() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (n, k) = (64usize, 256usize);
    // Standard Xavier/Kaiming uniform weights for gs=32 and gs=128 (both asymmetric & symmetric)
    let w_data = pseudo_uniform(n * k, 505);
    let bias_data = pseudo_gaussian(n, 606);
    let w_t = DenseTensor::from_f32_slice(&ctx, &[n as i64, k as i64], &w_data).unwrap();
    let bias_t = DenseTensor::from_f32_slice(&ctx, &[n as i64], &bias_data).unwrap();

    for &group_size in &[32usize, 128usize] {
        // Asymmetric (qzeros = Some)
        let (qw_a, sc_a, qz_a) = pack_group_int4_weights(&ctx, &w_t, group_size).unwrap();
        // Symmetric (qzeros = None)
        let (qw_s, sc_s) = pack_group_int4_weights_symmetric(&ctx, &w_t, group_size).unwrap();

        let deq_a = dequant_canonical_group_int4(
            &qw_a.to_u32_vec(&ctx).unwrap(),
            &sc_a.to_f32_vec(&ctx).unwrap(),
            Some(&qz_a.to_u32_vec(&ctx).unwrap()),
            n,
            k,
            group_size,
        );
        let deq_s = dequant_canonical_group_int4(
            &qw_s.to_u32_vec(&ctx).unwrap(),
            &sc_s.to_f32_vec(&ctx).unwrap(),
            None,
            n,
            k,
            group_size,
        );

        for &(dims, m) in &[(&[1i64, k as i64][..], 1usize), (&[2, 4, k as i64][..], 8usize)] {
            let x_data = pseudo_gaussian(m * k, 700 + group_size as u64 + m as u64);
            let x_t = DenseTensor::from_f32_slice(&ctx, dims, &x_data).unwrap();
            let dense_ref = dense_linear_ref(&x_data, &w_data, Some(&bias_data), m, n, k);
            let deq_ref_a = dense_linear_ref(&x_data, &deq_a, Some(&bias_data), m, n, k);
            let deq_ref_s = dense_linear_ref(&x_data, &deq_s, Some(&bias_data), m, n, k);

            let y_asym = quantized_linear_group_int4(
                &ctx,
                &x_t,
                &qw_a,
                &sc_a,
                Some(&qz_a),
                group_size,
                Some(&bias_t),
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
            let cos_a = cosine_sim(&y_asym, &dense_ref);
            let parity_a = max_abs_err(&y_asym, &deq_ref_a);

            let y_sym = quantized_linear_group_int4(
                &ctx,
                &x_t,
                &qw_s,
                &sc_s,
                None,
                group_size,
                Some(&bias_t),
            )
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
            let cos_s = cosine_sim(&y_sym, &dense_ref);
            let parity_s = max_abs_err(&y_sym, &deq_ref_s);

            println!(
                "[Group-INT4 gs={group_size:3}] M={m} asym_cos={cos_a:.6} (parity={parity_a:.2e}) sym_cos={cos_s:.6} (parity={parity_s:.2e})"
            );
            assert!(parity_a < 1e-4, "Group-INT4 asym parity err {parity_a}");
            assert!(parity_s < 1e-4, "Group-INT4 sym parity err {parity_s}");
            assert!(cos_a > 0.995, "Group-INT4 asym cosine {cos_a:.6} <= 0.995");
            assert!(cos_s > 0.995, "Group-INT4 sym cosine {cos_s:.6} <= 0.995");
        }
    }

    // Also verify Gaussian weights at gs=32 for both asymmetric and symmetric
    let w_gauss = pseudo_gaussian(n * k, 515);
    let wg_t = DenseTensor::from_f32_slice(&ctx, &[n as i64, k as i64], &w_gauss).unwrap();
    let (qw_ga, sc_ga, qz_ga) = pack_group_int4_weights(&ctx, &wg_t, 32).unwrap();
    let (qw_gs, sc_gs) = pack_group_int4_weights_symmetric(&ctx, &wg_t, 32).unwrap();
    let xg = pseudo_gaussian(5 * k, 525);
    let xg_t = DenseTensor::from_f32_slice(&ctx, &[5, k as i64], &xg).unwrap();
    let ref_g = dense_linear_ref(&xg, &w_gauss, Some(&bias_data), 5, n, k);
    let y_ga = quantized_linear_group_int4(&ctx, &xg_t, &qw_ga, &sc_ga, Some(&qz_ga), 32, Some(&bias_t))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let y_gs = quantized_linear_group_int4(&ctx, &xg_t, &qw_gs, &sc_gs, None, 32, Some(&bias_t))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let cos_ga = cosine_sim(&y_ga, &ref_g);
    let cos_gs = cosine_sim(&y_gs, &ref_g);
    println!("[Group-INT4 Gaussian gs=32] asym_cos={cos_ga:.6} sym_cos={cos_gs:.6}");
    assert!(cos_ga > 0.995);
    assert!(cos_gs > 0.995);

    // Verify AWQ [K, N/8] -> canonical N-major repacker bit-exactness
    let (rn, rk, rgs) = (16usize, 64usize, 32usize);
    let r_groups = rk / rgs;
    let mut awq_qw = vec![0u32; rk * (rn / 8)];
    let mut awq_sc = vec![0.0f32; r_groups * rn];
    let mut awq_qz = vec![0u32; r_groups * (rn / 8)];
    let mut expected_w = vec![0.0f32; rn * rk];

    let mut state = 12345u32;
    let mut next_u4 = || -> u8 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((state >> 24) & 0x0F) as u8
    };
    let mut z_grid = vec![0u8; r_groups * rn];
    for g in 0..r_groups {
        for col in 0..rn {
            awq_sc[g * rn + col] = 0.05f32 * ((col % 7 + 1) as f32);
            z_grid[g * rn + col] = next_u4();
        }
        for nw in 0..(rn / 8) {
            let mut nibs = [0u8; 8];
            for j in 0..8 {
                nibs[j] = z_grid[g * rn + nw * 8 + j];
            }
            awq_qz[g * (rn / 8) + nw] = AwqInt4Codec::pack_word(nibs);
        }
    }
    for row_k in 0..rk {
        let g = row_k / rgs;
        for nw in 0..(rn / 8) {
            let mut nibs = [0u8; 8];
            for j in 0..8 {
                let q = next_u4();
                nibs[j] = q;
                let col = nw * 8 + j;
                expected_w[col * rk + row_k] =
                    ((q as i32) - (z_grid[g * rn + col] as i32)) as f32 * awq_sc[g * rn + col];
            }
            awq_qw[row_k * (rn / 8) + nw] = AwqInt4Codec::pack_word(nibs);
        }
    }

    let awq_qw_t = DenseTensor::from_u32_slice(&ctx, &[rk as i64, (rn / 8) as i64], &awq_qw).unwrap();
    let awq_sc_t = DenseTensor::from_f32_slice(&ctx, &[r_groups as i64, rn as i64], &awq_sc).unwrap();
    let awq_qz_t =
        DenseTensor::from_u32_slice(&ctx, &[r_groups as i64, (rn / 8) as i64], &awq_qz).unwrap();
    let (c_qw, c_sc, c_qz) =
        repack_awq_k_major_to_n_major(&ctx, &awq_qw_t, &awq_sc_t, &awq_qz_t, rgs).unwrap();

    let rx = pseudo_gaussian(3 * rk, 808);
    let rx_t = DenseTensor::from_f32_slice(&ctx, &[3, rk as i64], &rx).unwrap();
    let ry_awq = quantized_linear_group_int4(&ctx, &rx_t, &c_qw, &c_sc, Some(&c_qz), rgs, None)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let ry_ref = dense_linear_ref(&rx, &expected_w, None, 3, rn, rk);
    let awq_err = max_abs_err(&ry_awq, &ry_ref);
    println!("[AWQ Repack Parity] max_abs_err={awq_err:.2e}");
    assert!(awq_err < 1e-4);

    // Verify GPTQ [K/8, N] -> canonical N-major repacker bit-exactness (both v1 and v2 dispatch)
    let mut gptq_qw = vec![0u32; (rk / 8) * rn];
    let mut gptq_qz_v2 = vec![0u32; r_groups * (rn / 8)];
    for kw in 0..(rk / 8) {
        for col in 0..rn {
            let mut nibs = [0u8; 8];
            for b in 0..8 {
                let row_k = kw * 8 + b;
                let g = row_k / rgs;
                let q = next_u4();
                nibs[b] = q;
                expected_w[col * rk + row_k] =
                    ((q as i32) - (z_grid[g * rn + col] as i32)) as f32 * awq_sc[g * rn + col];
            }
            gptq_qw[kw * rn + col] = GptqInt4Codec::pack_word_seq(nibs);
        }
    }
    for g in 0..r_groups {
        for nw in 0..(rn / 8) {
            let mut nibs = [0u8; 8];
            for j in 0..8 {
                nibs[j] = z_grid[g * rn + nw * 8 + j];
            }
            gptq_qz_v2[g * (rn / 8) + nw] = GptqInt4Codec::pack_word_seq(nibs);
        }
    }
    let gptq_qw_t =
        DenseTensor::from_u32_slice(&ctx, &[(rk / 8) as i64, rn as i64], &gptq_qw).unwrap();
    let gptq_qz_t =
        DenseTensor::from_u32_slice(&ctx, &[r_groups as i64, (rn / 8) as i64], &gptq_qz_v2).unwrap();
    let (g_qw, g_sc, g_qz) = repack_group_int4_to_canonical(
        &ctx,
        GroupInt4Layout::GptqColPacked,
        &gptq_qw_t,
        &awq_sc_t,
        Some(&gptq_qz_t),
        rgs,
    )
    .unwrap();
    let ry_gptq = quantized_linear_group_int4(&ctx, &rx_t, &g_qw, &g_sc, g_qz.as_ref(), rgs, None)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let ry_gptq_ref = dense_linear_ref(&rx, &expected_w, None, 3, rn, rk);
    let gptq_err = max_abs_err(&ry_gptq, &ry_gptq_ref);
    println!("[GPTQ Repack Parity] max_abs_err={gptq_err:.2e}");
    assert!(gptq_err < 1e-4);

    // Also verify v1_plus_one direct call compiles and executes cleanly
    let (_g1_qw, _g1_sc, g1_qz) = repack_gptq_col_packed_to_n_major(
        &ctx,
        &gptq_qw_t,
        &awq_sc_t,
        Some(&gptq_qz_t),
        rgs,
        true,
    )
    .unwrap();
    assert!(g1_qz.is_some());
}

#[test]
fn test_fp8_scaled_linear_e4m3_and_e5m2() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let (n, k) = (64usize, 128usize);
    let w_data = pseudo_gaussian(n * k, 909);
    let bias_data = pseudo_gaussian(n, 1010);
    let w_t = DenseTensor::from_f32_slice(&ctx, &[n as i64, k as i64], &w_data).unwrap();
    let bias_t = DenseTensor::from_f32_slice(&ctx, &[n as i64], &bias_data).unwrap();

    for &is_e5m2 in &[false, true] {
        for &per_channel in &[false, true] {
            let (w_fp8, w_scale) = if is_e5m2 {
                quantize_weight_to_fp8_e5m2(&ctx, &w_t, per_channel).unwrap()
            } else {
                quantize_weight_to_fp8_e4m3(&ctx, &w_t, per_channel).unwrap()
            };
            assert_eq!(w_scale.numel(), if per_channel { n } else { 1 });

            for &m in &[1usize, 32usize] {
                let x_data = pseudo_gaussian(m * k, 1100 + m as u64);
                let x_t = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &x_data).unwrap();
                let y_t = fp8_scaled_linear(
                    &ctx,
                    &x_t,
                    &w_fp8,
                    &w_scale,
                    is_e5m2,
                    Some(&bias_t),
                )
                .unwrap();
                let y_vec = y_t.to_f32_vec(&ctx).unwrap();
                let ref_vec = dense_linear_ref(&x_data, &w_data, Some(&bias_data), m, n, k);
                let cos = cosine_sim(&y_vec, &ref_vec);
                let fmt_name = if is_e5m2 { "E5M2" } else { "E4M3FN" };
                let sc_name = if per_channel { "per-ch" } else { "scalar" };
                println!("[FP8 {fmt_name:<6} {sc_name:<6}] M={m:2} y_cos={cos:.6}");
                assert!(
                    cos > 0.998,
                    "FP8 {fmt_name} ({sc_name}) M={m} cosine {cos:.6} <= 0.998"
                );
            }
        }
    }

    // 3D BF16 activation test with per-channel E4M3FN
    let (w_fp8, w_scale) = quantize_weight_to_fp8_e4m3(&ctx, &w_t, true).unwrap();
    let x_data = pseudo_gaussian(2 * 3 * k, 1212);
    let x_bf16 = DenseTensor::from_f32_slice(&ctx, &[2, 3, k as i64], &x_data)
        .unwrap()
        .cast(&ctx, ScalarDType::BF16)
        .unwrap();
    let y_bf16 = fp8_scaled_linear(&ctx, &x_bf16, &w_fp8, &w_scale, false, Some(&bias_t)).unwrap();
    assert_eq!(y_bf16.dtype(), ScalarDType::BF16);
    assert_eq!(y_bf16.dims()[..3], [2, 3, n]);
    let cos_bf16 = cosine_sim(
        &y_bf16.to_f32_vec(&ctx).unwrap(),
        &dense_linear_ref(&x_data, &w_data, Some(&bias_data), 6, n, k),
    );
    println!("[FP8 E4M3FN BF16 3D] y_cos={cos_bf16:.6}");
    assert!(cos_bf16 > 0.998);
}

#[test]
fn test_fused_residual_rmsnorm_and_fused_silu_mul() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let eps = 1e-6f32;

    for &(dims, hidden) in &[(&[7i64, 128i64][..], 128usize), (&[2, 5, 256][..], 256usize)] {
        let total: usize = dims.iter().map(|&d| d as usize).product();
        let res_data = pseudo_gaussian(total, 1313 + hidden as u64);
        let del_data = pseudo_gaussian(total, 1414 + hidden as u64);
        let w_data = pseudo_gaussian(hidden, 1515 + hidden as u64);

        let res_t = DenseTensor::from_f32_slice(&ctx, dims, &res_data).unwrap();
        let del_t = DenseTensor::from_f32_slice(&ctx, dims, &del_data).unwrap();
        let w_t = DenseTensor::from_f32_slice(&ctx, &[hidden as i64], &w_data).unwrap();

        let (fused_res, fused_norm) =
            fused_residual_rmsnorm(&ctx, &res_t, &del_t, &w_t, eps).unwrap();
        let unfused_res = add(&ctx, &res_t, &del_t).unwrap();
        let (unfused_norm, _rstd) = rmsnorm(&ctx, &unfused_res, &w_t, eps).unwrap();

        let err_res = max_abs_err(
            &fused_res.to_f32_vec(&ctx).unwrap(),
            &unfused_res.to_f32_vec(&ctx).unwrap(),
        );
        let err_norm = max_abs_err(
            &fused_norm.to_f32_vec(&ctx).unwrap(),
            &unfused_norm.to_f32_vec(&ctx).unwrap(),
        );
        println!(
            "[Fused Residual+RMSNorm hidden={hidden}] err_res={err_res:.2e} err_norm={err_norm:.2e}"
        );
        assert!(err_res < 1e-5, "residual mismatch {err_res}");
        assert!(err_norm < 1e-5, "rmsnorm mismatch {err_norm}");

        // BF16 fused_residual_rmsnorm smoke check
        let res_bf16 = res_t.cast(&ctx, ScalarDType::BF16).unwrap();
        let del_bf16 = del_t.cast(&ctx, ScalarDType::BF16).unwrap();
        let w_bf16 = w_t.cast(&ctx, ScalarDType::BF16).unwrap();
        let (nr_bf16, nm_bf16) =
            fused_residual_rmsnorm(&ctx, &res_bf16, &del_bf16, &w_bf16, eps).unwrap();
        assert_eq!(nr_bf16.dtype(), ScalarDType::BF16);
        assert_eq!(nm_bf16.dtype(), ScalarDType::BF16);
        assert!(
            cosine_sim(
                &nm_bf16.to_f32_vec(&ctx).unwrap(),
                &unfused_norm.to_f32_vec(&ctx).unwrap()
            ) > 0.9999
        );
    }

    // Fused SiLU-Mul exact parity with swiglu on F32 + native BF16/F16 support
    let g_data = pseudo_gaussian(2 * 5 * 192, 1616);
    let u_data = pseudo_gaussian(2 * 5 * 192, 1717);
    let g_t = DenseTensor::from_f32_slice(&ctx, &[2, 5, 192], &g_data).unwrap();
    let u_t = DenseTensor::from_f32_slice(&ctx, &[2, 5, 192], &u_data).unwrap();
    let y_fused = fused_silu_mul(&ctx, &g_t, &u_t).unwrap();
    let y_swiglu = swiglu(&ctx, &g_t, &u_t).unwrap();
    let err_silu = max_abs_err(
        &y_fused.to_f32_vec(&ctx).unwrap(),
        &y_swiglu.to_f32_vec(&ctx).unwrap(),
    );
    println!("[Fused SiLU-Mul F32] max_abs_err={err_silu:.2e}");
    assert!(err_silu < 1e-6);

    let g_bf16 = g_t.cast(&ctx, ScalarDType::BF16).unwrap();
    let u_bf16 = u_t.cast(&ctx, ScalarDType::BF16).unwrap();
    let y_bf16 = fused_silu_mul(&ctx, &g_bf16, &u_bf16).unwrap();
    assert_eq!(y_bf16.dtype(), ScalarDType::BF16);
    assert!(
        cosine_sim(
            &y_bf16.to_f32_vec(&ctx).unwrap(),
            &y_swiglu.to_f32_vec(&ctx).unwrap()
        ) > 0.9999
    );

    // Confirm graph_capture_service() is publicly accessible on ComputeContext
    assert!(ctx.graph_capture_service().is_none());

    // Confirm CUDA shader sources expose all expected global entry points
    for entry in [
        "synop_gguf_q4_0_linear",
        "synop_gguf_q8_0_linear",
        "synop_gguf_q4_k_linear",
        "synop_gguf_q6_k_linear",
        "synop_group_int4_linear",
        "synop_gguf_q4_0_linear_tile8",
        "synop_gguf_q8_0_linear_tile8",
        "synop_gguf_q4_k_linear_tile8",
        "synop_gguf_q6_k_linear_tile8",
        "synop_group_int4_linear_tile8",
    ] {
        assert!(QUANT_LINEAR_CUDA_SRC.contains(entry), "missing {entry}");
    }
    for entry in [
        "synop_fp8_warp_gemv",
        "synop_fp8_warp_gemv_vec16",
        "synop_fp8_warp_gemv_vec16_tile4",
        "synop_fp8_zero_u32_one",
        "synop_fp8_reduce_absmax_typed",
        "synop_fp8_quantize_x_padded",
        "synop_fp8_epilogue_typed",
        "synop_fused_residual_rmsnorm_typed",
        "synop_fused_silu_mul_typed",
    ] {
        assert!(FUSED_DECODE_CUDA_SRC.contains(entry), "missing {entry}");
    }
}
