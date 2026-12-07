//! Release throughput microbenchmark for `synop-dtype` hot paths.
//! Run with: `cargo test -p synop-dtype --release --test perf_bench -- --nocapture`

use std::hint::black_box;
use std::time::Instant;
use synop_dtype::*;

fn bench_gelem_per_s<F: FnMut()>(name: &str, elems_per_iter: usize, iters: usize, mut f: F) {
    // Warmup
    for _ in 0..16 {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let dt = t0.elapsed().as_secs_f64();
    let total_elems = (elems_per_iter as f64) * (iters as f64);
    let gelem_s = total_elems / dt / 1e9;
    println!(
        "{name:<32} | {gelem_s:>7.3} GElem/s | {:>7.2} ns/blk",
        dt * 1e9 / (iters as f64)
    );
}

#[test]
fn bench_hot_paths() {
    let n = 4096usize;
    let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0137).sin() * 2.5).collect();
    let rhs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0211).cos() * 1.5).collect();
    let mut dec = vec![0.0f32; n];

    // 1. F16 decode / encode
    let f16_vec: Vec<F16> = src.iter().map(|&x| F16::from_f32(x)).collect();
    bench_gelem_per_s("F16::to_f32 (4096)", n, 2000, || {
        for (i, &h) in f16_vec.iter().enumerate() {
            dec[i] = h.to_f32();
        }
        black_box(&dec);
    });
    let mut f16_out = vec![F16::ZERO; n];
    bench_gelem_per_s("F16::from_f32 (4096)", n, 2000, || {
        for (i, &x) in src.iter().enumerate() {
            f16_out[i] = F16::from_f32(x);
        }
        black_box(&f16_out);
    });

    // 2. BF16 decode / encode
    let bf16_vec: Vec<BF16> = src.iter().map(|&x| BF16::from_f32(x)).collect();
    bench_gelem_per_s("BF16::to_f32 (4096)", n, 2000, || {
        for (i, &h) in bf16_vec.iter().enumerate() {
            dec[i] = h.to_f32();
        }
        black_box(&dec);
    });
    let mut bf16_out = vec![BF16::ZERO; n];
    bench_gelem_per_s("BF16::from_f32 (4096)", n, 2000, || {
        for (i, &x) in src.iter().enumerate() {
            bf16_out[i] = BF16::from_f32(x);
        }
        black_box(&bf16_out);
    });

    // 3. FP8 E4M3FN decode / encode
    let fp8_vec: Vec<F8E4M3FN> = src.iter().map(|&x| F8E4M3FN::from_f32(x)).collect();
    bench_gelem_per_s("F8E4M3FN::to_f32 (4096)", n, 2000, || {
        for (i, &h) in fp8_vec.iter().enumerate() {
            dec[i] = h.to_f32();
        }
        black_box(&dec);
    });

    // 4. MXFP4 decode & dot
    let mut mx4_d = vec![0u8; n / 2];
    let mut mx4_s = vec![F8E8M0FNU::ONE; n / 32];
    Mxfp4Codec::encode_blocks(&src, &mut mx4_d, &mut mx4_s, RoundingMode::NearestEven).unwrap();
    let mx4_s_raw: Vec<u8> = mx4_s.iter().map(|x| x.to_bits()).collect();
    let mx4_view = MicroscalingBlockView::new_mx(QuantScheme::Mxfp4E2M1, &mx4_d, &mx4_s_raw).unwrap();
    bench_gelem_per_s("Mxfp4::decode_blocks (4096)", n, 2000, || {
        Mxfp4Codec::decode_blocks(mx4_view, &mut dec).unwrap();
        black_box(&dec);
    });
    bench_gelem_per_s("Mxfp4::dot_mx_view_f32 (4096)", n, 2000, || {
        let v = QuantizedDotF32::dot_mx_view_f32(mx4_view, &rhs).unwrap();
        black_box(v);
    });

    // 5. MXFP6_E2M3 decode & dot
    let mut mx6_d = vec![0u8; (n / 32) * 24];
    let mut mx6_s = vec![F8E8M0FNU::ONE; n / 32];
    Mxfp6E2M3Codec::encode_blocks(&src, &mut mx6_d, &mut mx6_s, RoundingMode::NearestEven).unwrap();
    let mx6_s_raw: Vec<u8> = mx6_s.iter().map(|x| x.to_bits()).collect();
    let mx6_view = MicroscalingBlockView::new_mx(QuantScheme::Mxfp6E2M3, &mx6_d, &mx6_s_raw).unwrap();
    bench_gelem_per_s("Mxfp6E2M3::decode_blocks (4096)", n, 2000, || {
        Mxfp6E2M3Codec::decode_blocks(mx6_view, &mut dec).unwrap();
        black_box(&dec);
    });
    bench_gelem_per_s("Mxfp6E2M3::dot_mx_view_f32", n, 2000, || {
        let v = QuantizedDotF32::dot_mx_view_f32(mx6_view, &rhs).unwrap();
        black_box(v);
    });

    // 6. MXFP8_E4M3 decode & dot
    let mut mx8_d = vec![0u8; n];
    let mut mx8_s = vec![F8E8M0FNU::ONE; n / 32];
    Mxfp8E4M3Codec::encode_blocks(&src, &mut mx8_d, &mut mx8_s, RoundingMode::NearestEven).unwrap();
    let mx8_s_raw: Vec<u8> = mx8_s.iter().map(|x| x.to_bits()).collect();
    let mx8_view = MicroscalingBlockView::new_mx(QuantScheme::Mxfp8E4M3, &mx8_d, &mx8_s_raw).unwrap();
    bench_gelem_per_s("Mxfp8E4M3::dot_mx_view_f32", n, 2000, || {
        let v = QuantizedDotF32::dot_mx_view_f32(mx8_view, &rhs).unwrap();
        black_box(v);
    });

    // 7. GGUF Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 dot
    for &(name, scheme) in &[
        ("GGUF Q4_0 dot_f32 (4096)", QuantScheme::GgufQ4_0),
        ("GGUF Q8_0 dot_f32 (4096)", QuantScheme::GgufQ8_0),
        ("GGUF Q4_K dot_f32 (4096)", QuantScheme::GgufQ4_K),
        ("GGUF Q5_K dot_f32 (4096)", QuantScheme::GgufQ5_K),
        ("GGUF Q6_K dot_f32 (4096)", QuantScheme::GgufQ6_K),
        ("BitNet158 dot_f32 (4096)", QuantScheme::BitNet158),
    ] {
        let c = QuantBlockRegistry::codec(scheme);
        let mut qb = vec![0u8; c.required_dst_bytes(n).unwrap()];
        let mut sb = vec![0.0f32; c.required_scale_f32s(n).unwrap()];
        c.encode_from_f32(&src, &mut qb, &mut sb, RoundingMode::NearestEven).unwrap();
        bench_gelem_per_s(name, n, 2000, || {
            let v = c.dot_f32(&qb, &sb, &rhs).unwrap();
            black_box(v);
        });
    }
}
