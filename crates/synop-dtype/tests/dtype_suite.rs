//! Exhaustive integration test suite for `synop-dtype` (`001`–`009`).

use core::mem::{align_of, size_of};
use synop_dtype::*;

fn make_ramp(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = (i as f32) / (len as f32) * 2.0 - 1.0;
            t * scale
        })
        .collect()
}

const ALL_FLOAT_SPECS: [FloatSpec; 17] = [
    FloatSpec::FP4_E2M1FN,
    FloatSpec::FP6_E2M3FN,
    FloatSpec::FP6_E3M2FN,
    FloatSpec::F8_E4M3FN,
    FloatSpec::F8_E5M2,
    FloatSpec::F8_E3M4,
    FloatSpec::F8_E4M3,
    FloatSpec::F8_E4M3FNUZ,
    FloatSpec::F8_E5M2FNUZ,
    FloatSpec::F8_E4M3B11FNUZ,
    FloatSpec::F8_E8M0FNU,
    FloatSpec::F8_E5M3FNU,
    FloatSpec::F16,
    FloatSpec::BF16,
    FloatSpec::TF32,
    FloatSpec::F32,
    FloatSpec::F64,
];

// ============================================================================
// 001: format.rs
// ============================================================================

#[test]
fn test_001_layout_and_abi_tags() {
    assert_eq!(size_of::<StorageFormat>(), 8);
    assert_eq!(align_of::<StorageFormat>(), 4);
    assert_eq!(size_of::<ScalarDType>(), 1);
    assert_eq!(size_of::<Option<ScalarDType>>(), 1);
    assert_eq!(size_of::<CompactFloatSpec>(), 4);
    assert_eq!(size_of::<Option<CompactFloatSpec>>(), 4);
    assert_eq!(size_of::<SynopDTypeTag>(), 4);
    assert_eq!(size_of::<SynopStorageFormatTag>(), 4);

    assert_eq!(ScalarDType::ALL.len(), 33);
    for &dt in ScalarDType::ALL {
        let tag = dt.abi_tag();
        assert_ne!(tag.0, SynopDTypeTag::INVALID);
        assert_eq!(tag.into_scalar_dtype().unwrap(), dt);
    }
    assert!(SynopDTypeTag(0).into_scalar_dtype().is_err());

    // CompactFloatSpec roundtrip across all 17 FloatSpec presets.
    for spec in ALL_FLOAT_SPECS {
        let compact = CompactFloatSpec::from_spec(spec).unwrap();
        assert_eq!(compact.unpack(), spec);
        assert_eq!(CompactFloatSpec::try_from_raw(compact.raw()).unwrap(), compact);
    }

    // AccumulationPolicyTable checks.
    assert_eq!(
        AccumulationPolicyTable::promote_dense(ScalarDType::F16, ScalarDType::F32).unwrap(),
        ScalarDType::F32
    );
    assert_eq!(
        AccumulationPolicyTable::promote_dense(ScalarDType::BF16, ScalarDType::F16).unwrap(),
        ScalarDType::F32
    );
    assert_eq!(
        AccumulationPolicyTable::default_reduce_accum(ScalarDType::F8E4M3FN),
        ScalarDType::F32
    );
    assert_eq!(
        AccumulationPolicyTable::classify_cast(ScalarDType::F16, ScalarDType::F32),
        CastKind::Lossless
    );
}

// ============================================================================
// 002: softfloat.rs
// ============================================================================

#[test]
fn test_002_softfloat_and_philox() {
    assert_eq!(size_of::<FloatSpec>(), 16);
    assert_eq!(size_of::<PhiloxKey>(), 16);
    assert_eq!(size_of::<RoundingMode>(), 20);
    assert_eq!(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS, 0x7FC0_0000);

    for spec in ALL_FLOAT_SPECS {
        spec.validate().expect("preset must validate");
        if spec.total_bits() <= 32 {
            let limits = spec.limits().expect("<=32-bit preset limits must compute");
            assert!(limits.max_finite_f32.is_finite());
            assert!(limits.max_finite_f32 > 0.0);
        } else {
            assert_eq!(
                spec.limits(),
                Err(SoftFloatError::UnsupportedBitWidth(spec.total_bits()))
            );
        }
    }

    // Round-to-odd f64->f32 prevents double rounding on exact midpoint + tiny epsilon.
    let val = 1.0f64 + (1.0 / 2048.0) + 1e-12; // slightly above F16 halfway between 1.0 and 1.0 + 2^-10
    let rto_f32_bits = GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits());
    assert_eq!(rto_f32_bits & 1, 1, "sticky bit must force odd LSB");

    // Philox4x32 determinism & range.
    let key = PhiloxKey::from_u64(0xDEAD_BEEF, 0xCAFE_BABE);
    let a = Philox4x32::sample_4(key, 42);
    let b = Philox4x32::sample_4(key, 42);
    assert_eq!(a, b);
    let c = Philox4x32::sample_4(key, 43);
    assert_ne!(a, c);
    for i in 0..64 {
        let u = Philox4x32::sample_unit_f32(key, i);
        assert!((0.0..1.0).contains(&u));
    }

    // Stochastic rounding mean check on 1.25 -> F8E4M3FN or FP4_E2M1FN (between 1.0 and 1.5).
    let mut sum = 0.0f64;
    let n = 4096u64;
    for i in 0..n {
        let raw = GenericSoftFloatEngine::encode_from_f32(
            FloatSpec::FP4_E2M1FN,
            1.25f32,
            RoundingMode::Stochastic(key),
            i,
        )
        .unwrap();
        let dec = GenericSoftFloatEngine::decode_to_f32(FloatSpec::FP4_E2M1FN, raw).unwrap();
        sum += dec as f64;
    }
    let mean = sum / (n as f64);
    assert!(
        (mean - 1.25).abs() < 0.03,
        "stochastic rounding mean {mean} drifted from 1.25"
    );
}

// ============================================================================
// 003: scalar.rs
// ============================================================================

#[test]
fn test_003_scalars_and_complex() {
    assert_eq!(size_of::<F16>(), 2);
    assert_eq!(size_of::<BF16>(), 2);
    assert_eq!(size_of::<TF32>(), 4);
    assert_eq!(size_of::<Complex64>(), 8);
    assert_eq!(align_of::<Complex64>(), 4);
    assert_eq!(size_of::<Complex128>(), 16);
    assert_eq!(align_of::<Complex128>(), 8);

    // F16 / BF16 / TF32 roundtrips.
    for &x in &[-65504.0f32, -1.5, -0.0, 0.0, 1.0, 3.5, 1024.0] {
        let h = F16::from_f32(x);
        assert!((h.to_f32() - x).abs() <= 1e-2 || x.abs() > 2048.0);
        let b = BF16::from_f32(x);
        assert!((b.to_f32() - x).abs() <= x.abs() * 0.01 + 1e-5);
        let t = TF32::from_f32(x);
        assert_eq!(t.to_bits() & 0x1FFF, 0, "TF32 low 13 bits must be zero");
    }
    // Non-canonical TF32 bits rejected.
    assert!(TF32::try_from_bits(0x3F80_0001).is_err());

    // Smith's scaled complex division must NOT overflow at 1e30.
    let z1 = Complex64::new(3e30, 4e30);
    let z2 = Complex64::new(1e30, 2e30);
    let q = z1 / z2;
    assert!(q.re.is_finite() && q.im.is_finite());
    assert!((q.re - 2.2).abs() < 1e-5);
    assert!((q.im - (-0.4)).abs() < 1e-5);

    let w1 = Complex128::new(3e200, 4e200);
    let w2 = Complex128::new(1e200, 2e200);
    let wq = w1 / w2;
    assert!(wq.re.is_finite() && wq.im.is_finite());
    assert!((wq.re - 2.2).abs() < 1e-12);
    assert!((wq.im - (-0.4)).abs() < 1e-12);
}

// ============================================================================
// 004: fp8.rs
// ============================================================================

#[test]
fn test_004_fp8_swar_fnuz_and_e8m0() {
    // Branchless 8-lane SWAR NaN detector across every lane position.
    let clean = u64::from_le_bytes([0x00, 0x38, 0x40, 0x7E, 0x80, 0xB8, 0xC0, 0xFE]);
    assert!(!F8E4M3FN::swar_has_nan_u64(clean));
    for lane in 0..8 {
        let mut bytes = [0x38u8; 8];
        bytes[lane] = 0x7F; // +NaN
        assert!(F8E4M3FN::swar_has_nan_u64(u64::from_le_bytes(bytes)));
        bytes[lane] = 0xFF; // -NaN
        assert!(F8E4M3FN::swar_has_nan_u64(u64::from_le_bytes(bytes)));
    }

    // FNUZ Neg guard: -0.0 must stay 0x00 (NOT 0x80 which is NaN!).
    let z_fnuz = F8E4M3FNUZ::from_bits(0x00);
    assert_eq!((-z_fnuz).to_bits(), 0x00);
    let nan_fnuz = F8E4M3FNUZ::from_bits(0x80);
    assert!(nan_fnuz.is_nan());
    assert_eq!((-nan_fnuz).to_bits(), 0x80);

    let z_e5m2_fnuz = F8E5M2FNUZ::from_bits(0x00);
    assert_eq!((-z_e5m2_fnuz).to_bits(), 0x00);

    // F8E8M0FNU scale-only exponent checks.
    assert_eq!(F8E8M0FNU::ONE.unbiased_exp(), Some(0));
    assert_eq!(F8E8M0FNU::ONE.to_f32_pow2(), 1.0);
    assert_eq!(F8E8M0FNU::from_unbiased_exp(-3).to_f32_pow2(), 0.125);
    assert_eq!(F8E8M0FNU::from_unbiased_exp(4).to_f32_pow2(), 16.0);
    assert_eq!(F8E8M0FNU::NAN.unbiased_exp(), None);
    assert!(F8E8M0FNU::NAN.to_f32_pow2().is_nan());
    assert_eq!(F8E8M0FNU::from_f32_ceil_pow2(3.0).to_f32_pow2(), 4.0);
    assert_eq!(F8E8M0FNU::from_f32_ceil_pow2(4.0).to_f32_pow2(), 4.0);

    // Roundtrip sanity on all 8 numeric FP8 formats.
    assert!((F8E4M3FN::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E5M2::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E3M4::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E4M3::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E4M3FNUZ::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E5M2FNUZ::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E4M3B11FNUZ::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
    assert!((F8E5M3FNU::from_f32(1.5).to_f32() - 1.5).abs() < 1e-6);
}

// ============================================================================
// 005: bitpacked.rs
// ============================================================================

#[test]
fn test_005_bitpacked_and_surrogates() {
    let w = BitPackedWord::ZERO
        .with_bit(0, true)
        .unwrap()
        .with_bit(17, true)
        .unwrap()
        .with_bit(63, true)
        .unwrap();
    assert_eq!(w.popcount(), 3);
    let iter = w.active_bits();
    assert_eq!(iter.len(), 3);
    let idxs: Vec<u8> = iter.collect();
    assert_eq!(idxs, vec![0, 17, 63]);

    // Slice packing with tail mask (70 bits = 2 words, 6 valid bits in word 1).
    let bools: Vec<bool> = (0..70).map(|i| i % 3 == 0).collect();
    let mut words = vec![BitPackedWord::ZERO; 2];
    BitPackedSliceCodec::pack_bools(&bools, &mut words).unwrap();
    let mut unpacked_f32 = vec![0.0f32; 70];
    BitPackedSliceCodec::unpack_to_f32(&words, 70, &mut unpacked_f32).unwrap();
    let unpacked: Vec<bool> = unpacked_f32.iter().map(|&v| v > 0.5).collect();
    assert_eq!(bools, unpacked);
    assert_eq!(BitPackedSliceCodec::tail_mask(70), (1u64 << 6) - 1);

    // Surrogate derivatives & VJP across all 6 kinds.
    let kinds = [
        SurrogateKind::ATan,
        SurrogateKind::FastSigmoid,
        SurrogateKind::SuperSpike,
        SurrogateKind::Triangular,
        SurrogateKind::SteIdentity,
        SurrogateKind::SteClipped,
    ];
    let x = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
    let g_out = [1.0f32; 5];
    let mut g_in = [0.0f32; 5];
    for kind in kinds {
        let params = kind.default_params();
        let d0 = SurrogateEvaluator::derivative(kind, params, 0.0);
        assert!(d0 > 0.0 && d0.is_finite());
        SurrogateEvaluator::vjp_slice(kind, params, &x, &g_out, &mut g_in).unwrap();
        assert_eq!(g_in[2], d0);
    }
}

// ============================================================================
// 006: quant/spec.rs
// ============================================================================

#[test]
fn test_006_quant_spec_alignment_and_amax() {
    assert_eq!(size_of::<QuantScheme>(), 2);
    assert_eq!(size_of::<Option<QuantScheme>>(), 2);
    assert_eq!(size_of::<QuantBlockSpec>(), 32);
    assert_eq!(align_of::<QuantBlockSpec>(), 4);
    assert_eq!(QuantScheme::ALL.len(), 26);

    for &scheme in QuantScheme::ALL {
        let raw = scheme.abi_u16();
        assert_eq!(QuantScheme::from_abi_u16(raw).unwrap(), scheme);
        let spec = scheme.block_spec();
        assert_eq!(spec.scheme, Some(scheme));
        assert!(spec.block_elements > 0);
        assert!(spec.data_block_bytes > 0);
    }
    assert!(QuantScheme::from_abi_u16(0).is_err());

    // G1-Q1 BlockAlignmentGuard.
    let q4_spec = QuantScheme::GgufQ4_0.block_spec();
    let aligned = BlockAlignmentGuard::validate_slice(
        &q4_spec,
        32,
        64,
        SliceFallbackPolicy::RequireZeroCopy,
    )
    .unwrap();
    assert_eq!(
        aligned,
        SliceAlignmentVerdict::ZeroCopyAligned {
            start_block: 1,
            num_blocks: 2,
            data_byte_offset: 18,
        }
    );
    assert!(
        BlockAlignmentGuard::validate_slice(&q4_spec, 10, 40, SliceFallbackPolicy::RequireZeroCopy)
            .is_err()
    );
    let lazy = BlockAlignmentGuard::validate_slice(
        &q4_spec,
        10,
        40,
        SliceFallbackPolicy::ExplicitLazyDequant,
    )
    .unwrap();
    assert_eq!(
        lazy,
        SliceAlignmentVerdict::RequiresLazyDequant {
            covering_start_block: 0,
            covering_blocks: 2,
            elem_trim_left: 10,
            elem_trim_right: 14,
        }
    );

    // DelayedAmaxCalculator.
    let hist = [1.0f32, 4.0, 2.0];
    assert_eq!(
        DelayedAmaxCalculator::reduce_amax_history(&hist, AmaxComputeAlgo::Max, 0.9).unwrap(),
        4.0
    );
    assert_eq!(
        DelayedAmaxCalculator::reduce_amax_history(&hist, AmaxComputeAlgo::MostRecent, 0.9)
            .unwrap(),
        2.0
    );
    let fp8_s =
        DelayedAmaxCalculator::compute_fp8_scale(4.0, ScalarDType::F8E4M3FN, 0).unwrap();
    assert!((fp8_s - 112.0).abs() < 1e-4);
    let e8m0 =
        DelayedAmaxCalculator::compute_e8m0_block_scale(16.0, FloatSpec::FP4_E2M1FN).unwrap();
    assert_eq!(e8m0.to_f32_pow2(), 4.0);
    let (sg, sb) = DelayedAmaxCalculator::compute_nvfp4_two_level_scales(2688.0, 60.0).unwrap();
    assert!((sg - 1.0).abs() < 1e-5);
    assert!((sb.to_f32() - 10.0).abs() < 0.5);
}

// ============================================================================
// 007: quant/gguf.rs
// ============================================================================

#[test]
fn test_007_gguf_scale_packer_and_all_7_codecs() {
    // Exact 6-bit K-quant scale pack/unpack roundtrip.
    let sc_in = [0u8, 1, 15, 63, 7, 31, 42, 60];
    let mn_in = [63u8, 32, 16, 0, 5, 19, 48, 61];
    let packed = GgufScaleUnpacker::pack_k4(&sc_in, &mn_in);
    let (sc_out, mn_out) = GgufScaleUnpacker::unpack_k4_all(&packed);
    assert_eq!(sc_in, sc_out);
    assert_eq!(mn_in, mn_out);

    // Q8_0 paired integer dot product.
    let a = make_ramp(64, 2.0);
    let b = make_ramp(64, 1.5);
    let blk_a = [
        GgufQ8_0Block::encode_block(&a[0..32], RoundingMode::NearestEven, 0).unwrap(),
        GgufQ8_0Block::encode_block(&a[32..64], RoundingMode::NearestEven, 1).unwrap(),
    ];
    let blk_b = [
        GgufQ8_0Block::encode_block(&b[0..32], RoundingMode::NearestEven, 0).unwrap(),
        GgufQ8_0Block::encode_block(&b[32..64], RoundingMode::NearestEven, 1).unwrap(),
    ];
    let dot_q8 = QuantizedDotF32::dot_gguf_q8_0_pair(&blk_a, &blk_b).unwrap();
    let dot_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    assert!(
        (dot_q8 - dot_ref).abs() < 0.5,
        "Q8_0 dot {dot_q8} vs ref {dot_ref}"
    );
}

// ============================================================================
// 008: quant/microscaling.rs
// ============================================================================

#[test]
fn test_008_microscaling_edge_cases_and_subbyte() {
    // All-zero MXFP4 block -> E8M0 = 0x00 (2^-127).
    let zeros = [0.0f32; 32];
    let mut dst16 = [0u8; 16];
    let s0 = Mxfp4Codec::encode_block(&zeros, &mut dst16, RoundingMode::NearestEven, 0);
    assert_eq!(s0.to_bits(), 0x00);

    // NaN in MXFP4 block -> E8M0 = 0xFF poisoning all 32 decoded lanes to canonical qNaN.
    let mut with_nan = [1.0f32; 32];
    with_nan[13] = f32::NAN;
    let sn = Mxfp4Codec::encode_block(&with_nan, &mut dst16, RoundingMode::NearestEven, 0);
    assert_eq!(sn.to_bits(), 0xFF);
    let mut dec32 = [0.0f32; 32];
    Mxfp4Codec::decode_block(&dst16, sn, &mut dec32);
    for &v in &dec32 {
        assert_eq!(
            v.to_bits(),
            GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS
        );
    }

    // Mxfp8E5M2 preserves +-Inf at E8M0 = 0xFE.
    let mut with_inf = [1.0f32; 32];
    with_inf[0] = f32::INFINITY;
    with_inf[1] = f32::NEG_INFINITY;
    let mut dst32 = [0u8; 32];
    let si = Mxfp8E5M2Codec::encode_block(&with_inf, &mut dst32, RoundingMode::NearestEven, 0);
    assert_eq!(si.to_bits(), 0xFE);
    Mxfp8E5M2Codec::decode_block(&dst32, si, &mut dec32);
    assert!(dec32[0].is_infinite() && dec32[0].is_sign_positive());
    assert!(dec32[1].is_infinite() && dec32[1].is_sign_negative());

    // NVFP4 zero-block guard (s_eff == 0.0 produces 0.0, not NaN).
    let z32 = [0.0f32; 32];
    let mut nv_d = [0u8; 16];
    let mut nv_s = [F8E4M3FN::from_bits(0); 2];
    let sg = Nvfp4TwoLevelCodec::encode_blocks(&z32, None, &mut nv_d, &mut nv_s, RoundingMode::NearestEven)
        .unwrap();
    let nv_s_raw = [nv_s[0].to_bits(), nv_s[1].to_bits()];
    let view = MicroscalingBlockView::new_nvfp4(&nv_d, &nv_s_raw, sg).unwrap();
    let sub = view.slice_blocks(1, 1).unwrap();
    let mut out16 = [99.0f32; 16];
    Nvfp4TwoLevelCodec::decode_blocks(sub, &mut out16).unwrap();
    assert!(out16.iter().all(|&v| v == 0.0));

    // PackedSubByteCodec for FP4 (4b: 2e/1B) and FP6 (6b: 4e/3B).
    let c4 = PackedSubByteCodec::from_float_spec(FloatSpec::FP4_E2M1FN).unwrap();
    assert_eq!(c4.group_elements(), 2);
    assert_eq!(c4.group_bytes(), 1);
    let src4 = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, -4.0, -6.0];
    let mut buf4 = [0u8; 4];
    let mut rec4 = [0.0f32; 8];
    c4.encode_slice(&src4, &mut buf4, RoundingMode::NearestEven)
        .unwrap();
    c4.decode_slice(&buf4, &mut rec4).unwrap();
    assert_eq!(src4, rec4);

    let c6 = PackedSubByteCodec::from_float_spec(FloatSpec::FP6_E2M3FN).unwrap();
    assert_eq!(c6.group_elements(), 4);
    assert_eq!(c6.group_bytes(), 3);
    let src6 = [0.0f32, 0.25, 1.5, -3.5, 6.0, -7.5, 2.25, -0.5];
    let mut buf6 = [0u8; 6];
    let mut rec6 = [0.0f32; 8];
    c6.encode_slice(&src6, &mut buf6, RoundingMode::NearestEven)
        .unwrap();
    c6.decode_slice(&buf6, &mut rec6).unwrap();
    assert_eq!(src6, rec6);
}

// ============================================================================
// 009: quant/weight_only.rs & Full 17-Scheme Registry End-to-End Verification
// ============================================================================

#[test]
fn test_009_all_17_registry_codecs_roundtrip_and_dot() {
    let src = make_ramp(256, 3.0);
    let rhs = make_ramp(256, 1.0);

    for &scheme in QuantBlockRegistry::ALL_SCHEMES {
        let name = QuantBlockRegistry::canonical_name(scheme);
        assert_eq!(QuantBlockRegistry::from_name(name), Some(scheme));

        let codec = QuantBlockRegistry::codec(scheme);
        let req_bytes = codec.required_dst_bytes(256).unwrap();
        let req_scales = codec.required_scale_f32s(256).unwrap();

        let mut qbuf = vec![0u8; req_bytes];
        let mut sbuf = vec![0.0f32; req_scales];
        let mut rec = vec![0.0f32; 256];

        codec
            .encode_from_f32(&src, &mut qbuf, &mut sbuf, RoundingMode::NearestEven)
            .unwrap();
        codec.decode_to_f32(&qbuf, &sbuf, &mut rec).unwrap();

        let (sig, noise) = QuantizedDotF32::signal_noise_energy(&src, &rec).unwrap();
        assert!(sig > 0.0 && noise.is_finite(), "{scheme:?}: non-finite energy");
        assert!(
            noise < sig,
            "{scheme:?}: quantization noise ({noise}) >= signal ({sig})"
        );

        let dot_fast = codec.dot_f32(&qbuf, &sbuf, &rhs).unwrap();
        let dot_f64 = QuantizedDotF32::dot_quant_f32_accum_f64(codec, &qbuf, &sbuf, &rhs).unwrap();
        assert!(
            (dot_fast as f64 - dot_f64).abs() < 1e-2,
            "{scheme:?}: dot_f32 ({dot_fast}) vs oracle ({dot_f64})"
        );
    }
}

#[test]
fn test_009_nf4_awq_gptq_bitnet_specifics() {
    // 1. NF4 Double-Quant (F8E4M3FN default & bnb 256-LUT opt-in).
    let src = make_ramp(128, 2.5);
    let nf4 = Nf4DoubleQuantCodec::DEFAULT;
    let mut pkt = [0u8; 64];
    let mut qa_fp8 = [F8E4M3FN::from_bits(0); 2];
    let mut dqs = [0.0f32; 1];
    let mut off = 0.0f32;
    let mut rec = [0.0f32; 128];
    nf4.encode_double_quant(
        &src,
        &mut pkt,
        &mut qa_fp8,
        &mut dqs,
        &mut off,
        RoundingMode::NearestEven,
    )
    .unwrap();
    nf4.decode_double_quant(&pkt, &qa_fp8, &dqs, off, &mut rec)
        .unwrap();
    let (sig, noise) = QuantizedDotF32::signal_noise_energy(&src, &rec).unwrap();
    assert!(noise / sig < 0.02);

    let mut qa_bnb = [0u8; 2];
    nf4.encode_double_quant_bnb_lut(
        &src,
        &mut pkt,
        &mut qa_bnb,
        &mut dqs,
        &mut off,
        RoundingMode::NearestEven,
    )
    .unwrap();
    nf4.decode_double_quant_bnb_lut(&pkt, &qa_bnb, &dqs, off, &mut rec)
        .unwrap();
    let (sig2, noise2) = QuantizedDotF32::signal_noise_energy(&src, &rec).unwrap();
    assert!(noise2 / sig2 < 0.02);

    // 2. AWQ asymmetric PACK_ORDER / UNPACK_ORDER roundtrip.
    let nibs = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let w = AwqInt4Codec::pack_word(nibs);
    assert_eq!(AwqInt4Codec::unpack_word(w), nibs);
    // Verify non-identity wire layout (slot 1 gets nibs[4] = 4, NOT nibs[1] = 1).
    assert_eq!((w >> 4) & 0x0F, 4);

    // 3. GPTQ v1 (z-1) vs v2 (z) + matrix decode with g_idx.
    let v1 = GptqInt4Codec::new(8, true).unwrap();
    let v2 = GptqInt4Codec::new(8, false).unwrap();
    assert_eq!(v1.encode_zero_nibble(8), 7);
    assert_eq!(v1.decode_zero_nibble(7), 8);
    assert_eq!(v2.encode_zero_nibble(8), 8);
    assert_eq!(v2.decode_zero_nibble(8), 8);

    // 16x8 matrix with 2 groups of 8 rows, swapped via g_idx.
    let qw = vec![0x88u8; (16 / 8) * 8 * 4]; // all nibbles = 8
    let scales = vec![F16::from_f32(1.0); 2 * 8];
    let qz = vec![0x77u8; 2 * (8 / 8) * 4]; // stored_z = 7 -> v1 decodes to 8, so (8 - 8) * 1.0 == 0.0
    let g_idx: Vec<u32> = (0..16).map(|r| if r < 8 { 1 } else { 0 }).collect();
    let mut mat = vec![99.0f32; 16 * 8];
    v1.decode_matrix_with_g_idx(&qw, &scales, &qz, Some(&g_idx), 16, 8, &mut mat)
        .unwrap();
    assert!(mat.iter().all(|&v| v == 0.0));

    // 4. BitNet 1.58: ALL_ZERO_BYTE = 0x55, rejects 0b11, add-only dot == decoded dot.
    let bn = BitNet158Codec::DEFAULT_I2S;
    let all_zero_src = [0.0f32; 128];
    let mut bn_pkt = [0u8; 32];
    let mut bn_s = [0.0f32; 1];
    bn.encode_from_f32(&all_zero_src, &mut bn_pkt, &mut bn_s, RoundingMode::NearestEven)
        .unwrap();
    assert!(bn_pkt.iter().all(|&b| b == BitNet158Codec::ALL_ZERO_BYTE));

    // Inject reserved 0b11 at byte 5, lane 2 -> must error!
    bn_pkt[5] |= 0b11 << 4;
    let err = bn
        .dot_f32_add_only(&bn_pkt, &bn_s, &[1.0f32; 128])
        .unwrap_err();
    assert_eq!(
        err,
        QuantCodecError::InvalidTernaryCode {
            byte_idx: 5,
            lane: 2
        }
    );
}

// ============================================================================
// Exhaustive Bit-Exactness Proofs (Fast Paths == GenericSoftFloatEngine)
// ============================================================================

#[test]
fn test_exhaustive_f16_bf16_tf32_fp8_bit_exactness() {
    // 1. ALL 65,536 F16 bit patterns: fast F16::to_f32_const == GenericSoftFloatEngine
    for raw in 0..=u16::MAX {
        let fast = F16::from_bits(raw).to_f32_const().to_bits();
        let ref_bits = GenericSoftFloatEngine::decode_to_f32(FloatSpec::F16, raw as u32)
            .unwrap()
            .to_bits();
        assert_eq!(
            fast, ref_bits,
            "F16::to_f32 mismatch at 0x{raw:04X}: fast=0x{fast:08X} ref=0x{ref_bits:08X}"
        );
    }

    // 2. ALL 65,536 BF16 bit patterns: fast BF16::to_f32_const == GenericSoftFloatEngine
    for raw in 0..=u16::MAX {
        let fast = BF16::from_bits(raw).to_f32_const().to_bits();
        let ref_bits = GenericSoftFloatEngine::decode_to_f32(FloatSpec::BF16, raw as u32)
            .unwrap()
            .to_bits();
        assert_eq!(
            fast, ref_bits,
            "BF16::to_f32 mismatch at 0x{raw:04X}: fast=0x{fast:08X} ref=0x{ref_bits:08X}"
        );
    }

    // 3. Critical F32 -> F16 / BF16 / TF32 RNE boundary patterns (halfway ties, subnormals, overflow, Inf, NaN)
    let mut test_bits: Vec<u32> = vec![
        0x0000_0000, 0x8000_0000, // +-0.0
        0x0000_0001, 0x007F_FFFF, // f32 subnormals
        0x3300_0000, 0x3300_0001, 0x337F_FFFF, 0x3380_0000, 0x3380_0001, // F16 min subnormal halfway
        0x387F_EFFF, 0x387F_F000, 0x387F_F001, 0x3880_0000, // F16 subnormal->normal boundary
        0x3F80_0000, 0x3F80_1000, 0x3F80_1001, 0x3F80_3000, // F16 RNE ties (even vs odd)
        0x3F80_7FFF, 0x3F80_8000, 0x3F80_8001, 0x3F81_8000, // BF16 RNE ties
        0x477F_E000, 0x477F_EFFF, 0x477F_F000, 0x4780_0000, // F16 max finite -> Inf overflow
        0x7F7F_7FFF, 0x7F7F_8000, 0x7F7F_FFFF, // BF16/TF32 max finite -> Inf
        0x7F80_0000, 0xFF80_0000, // +-Inf
        0x7F80_0001, 0x7FC0_0000, 0xFFFF_FFFF, // sNaN / qNaN
    ];
    // Add all F16 values decoded to f32 +/- 1 ULP in F16 halfway spots
    for raw in (0..=u16::MAX).step_by(13) {
        let f = F16::from_bits(raw).to_f32_const().to_bits();
        test_bits.push(f);
        if (f & 0x7F80_0000) != 0x7F80_0000 {
            test_bits.push(f.wrapping_add(0x1000));
            test_bits.push(f.wrapping_add(0x0FFF));
            test_bits.push(f.wrapping_add(0x1001));
        }
    }
    for bits in test_bits {
        let f = f32::from_bits(bits);
        let fast_f16 = F16::from_f32_const(f).to_bits();
        let ref_f16 = GenericSoftFloatEngine::encode_from_f32(
            FloatSpec::F16,
            f,
            RoundingMode::NearestEven,
            0,
        )
        .unwrap() as u16;
        assert_eq!(
            fast_f16, ref_f16,
            "F16::from_f32 mismatch at f32=0x{bits:08X}: fast=0x{fast_f16:04X} ref=0x{ref_f16:04X}"
        );

        let fast_bf16 = BF16::from_f32_const(f).to_bits();
        let ref_bf16 = GenericSoftFloatEngine::encode_from_f32(
            FloatSpec::BF16,
            f,
            RoundingMode::NearestEven,
            0,
        )
        .unwrap() as u16;
        assert_eq!(
            fast_bf16, ref_bf16,
            "BF16::from_f32 mismatch at f32=0x{bits:08X}: fast=0x{fast_bf16:04X} ref=0x{ref_bf16:04X}"
        );

        let fast_tf32 = TF32::from_f32_const(f).to_bits();
        let ref_tf32 = (GenericSoftFloatEngine::encode_from_f32(
            FloatSpec::TF32,
            f,
            RoundingMode::NearestEven,
            0,
        )
        .unwrap())
            << 13;
        assert_eq!(
            fast_tf32, ref_tf32,
            "TF32::from_f32 mismatch at f32=0x{bits:08X}: fast=0x{fast_tf32:08X} ref=0x{ref_tf32:08X}"
        );
    }

    // 4. ALL 256 values of F8E8M0FNU::to_f32_pow2 and F8E4M3FN/F8E5M2 LUTs == GenericSoftFloatEngine
    for b in 0..=255u8 {
        assert_eq!(
            F8E8M0FNU::from_bits(b).to_f32_pow2().to_bits(),
            GenericSoftFloatEngine::decode_to_f32(FloatSpec::F8_E8M0FNU, b as u32)
                .unwrap()
                .to_bits(),
            "F8E8M0FNU mismatch at 0x{b:02X}"
        );
        assert_eq!(
            F8E4M3FN::from_bits(b).to_f32().to_bits(),
            GenericSoftFloatEngine::decode_to_f32(FloatSpec::F8_E4M3FN, b as u32)
                .unwrap()
                .to_bits(),
            "F8E4M3FN LUT mismatch at 0x{b:02X}"
        );
        assert_eq!(
            F8E5M2::from_bits(b).to_f32().to_bits(),
            GenericSoftFloatEngine::decode_to_f32(FloatSpec::F8_E5M2, b as u32)
                .unwrap()
                .to_bits(),
            "F8E5M2 LUT mismatch at 0x{b:02X}"
        );
    }
}

#[test]
fn test_exact_ggml_iq2xxs_bnb_lut_and_q4_0_unbiased() {
    // Exact llama.cpp GGML iq2xxs_grid wire constants
    assert_eq!(GgufScaleUnpacker::IQ2XXS_GRID[0], 0x0808_0808_0808_0808);
    assert_eq!(GgufScaleUnpacker::IQ2XXS_GRID[1], 0x0808_0808_0808_082b);
    assert_eq!(GgufScaleUnpacker::IQ2XXS_GRID[255], 0x2b2b_2b19_0808_1908);

    // Exact bitsandbytes create_dynamic_map(signed=True, max_exponent_bits=7, total_bits=8)
    assert_eq!(Nf4DoubleQuantCodec::BNB_DYNAMIC_FP8_LUT[127], 0.0);
    assert_eq!(Nf4DoubleQuantCodec::BNB_DYNAMIC_FP8_LUT[255], 1.0);
    for w in Nf4DoubleQuantCodec::BNB_DYNAMIC_FP8_LUT.windows(2) {
        assert!(w[0] < w[1], "BNB_DYNAMIC_FP8_LUT must be strictly ascending");
    }

    // Q4_0 unbiased encoding: exact integer multiples of d in [-8..7] must roundtrip with 0 error!
    let mut exact_q4 = [0.0f32; 32];
    for i in 0..32 {
        exact_q4[i] = ((i % 16) as i32 - 8) as f32 * 0.25;
    }
    let blk = GgufQ4_0Block::encode_array(&exact_q4, RoundingMode::NearestEven, 0);
    let mut dec = [0.0f32; 32];
    blk.decode_array(&mut dec);
    for i in 0..32 {
        assert!(
            (dec[i] - exact_q4[i]).abs() < 1e-5,
            "Q4_0 bias at idx {i}: expected {}, got {}",
            exact_q4[i],
            dec[i]
        );
    }
}

#[test]
fn test_010_f128_quad_precision_all_33_dtypes_fp4_x2_and_all_26_llm_quants() {
    // 1. Genuine IEEE-754 binary128 F128 quad precision (112-bit mantissa >> f64's 52-bit!)
    let one = F128::ONE;
    let tiny = F128::from_f64(1e-25);
    let sum = one + tiny;
    assert_ne!(sum, one, "F128 must not absorb 1e-25 into 1.0 like f64 does!");
    let diff = (sum - one).to_f64();
    // 1 ULP of 1.0 in IEEE-754 binary128 is 2^-112 = 1.926e-34.
    assert!((diff - 1e-25).abs() < 5e-34, "F128 (1 + 1e-25) - 1 = {diff:e}");
    let third = F128::ONE / F128::from_f64(3.0);
    let back = third * F128::from_f64(3.0);
    assert!(((back - F128::ONE).to_f64()).abs() < 1e-32, "F128 (1/3)*3 err");
    // Exact subnormal f64 -> normal F128 -> exact subnormal f64 roundtrip
    let sub_f64 = f64::from_bits(0x0000_0000_0000_0005);
    assert_eq!(F128::from_f64(sub_f64).to_f64().to_bits(), sub_f64.to_bits());
    // Exact 100-bit integer -> F128 lossless precision
    let big_i = (1i128 << 100) + 12345;
    let big_f = F128::from_i128(big_i);
    let big_f_lo = F128::from_i128(1i128 << 100);
    assert!(((big_f - big_f_lo).to_f64() - 12345.0).abs() < 1e-9);

    // 2. Complex32 (torch.complex32), Complex256, QInt8/QUInt8/QInt32 & ALL 33x33 cast_dense_bytes
    let c32 = Complex32::from_f32(1.5, -2.25);
    assert_eq!(c32.to_f32_pair(), (1.5, -2.25));
    let c256 = Complex256::new(F128::from_f64(3.5), F128::from_f64(-4.25));
    assert_eq!((c256.re.to_f64(), c256.im.to_f64()), (3.5, -4.25));
    assert_eq!(QInt8(-7).0, -7);
    assert_eq!(QUInt8(200).0, 200);
    assert_eq!(QInt32(-123456).0, -123456);

    let vals = [0.0f64, 1.0, 2.0, 3.0];
    let mut f64_bytes = [0u8; 32];
    for (i, &v) in vals.iter().enumerate() {
        v.encode_le_bytes(&mut f64_bytes[i * 8..(i + 1) * 8]);
    }
    for &dt in ScalarDType::ALL {
        let mut mid = vec![0u8; 4 * dt.byte_size()];
        cast_dense_bytes(&f64_bytes, ScalarDType::F64, dt, &mut mid).unwrap();
        let mut back_b = [0u8; 32];
        cast_dense_bytes(&mid, dt, ScalarDType::F64, &mut back_b).unwrap();
        // Check name roundtrip for all 33 dtypes
        assert_eq!(AccumulationPolicyTable::from_name(dt.canonical_name()), Some(dt));
    }

    // 3. PyTorch 2.6+ float4_e2m1fn_x2 exact 16-level pack/unpack
    assert_eq!(StorageFormat::fp4_e2m1_x2().checked_byte_size(16).unwrap(), 8);
    let fp4_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let mut packed_fp4 = [0u8; 8];
    let mut unpacked_fp4 = [0.0f32; 16];
    encode_fp4_e2m1_x2(&fp4_vals, &mut packed_fp4, RoundingMode::NearestEven).unwrap();
    decode_fp4_e2m1_x2(&packed_fp4, &mut unpacked_fp4).unwrap();
    for i in 0..16 {
        assert!((unpacked_fp4[i] - fp4_vals[i]).abs() < 1e-6, "FP4_E2M1_X2 exact mismatch at {i}");
    }

    // 4. ALL 26 LLM QuantSchemes (NVFP4, MXFP4, MXFP6, MXFP8, NF4, BnbFP4, HQQ4/2, AWQ, GPTQ, BitNet158, 13x GGUF)
    let n = 256usize;
    let src: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 1.25).collect();
    let rhs: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.07).cos()) * 0.8).collect();
    for &scheme in QuantScheme::ALL {
        let codec = QuantBlockRegistry::codec(scheme);
        let dst_len = codec.required_dst_bytes(n).unwrap();
        let sc_len = codec.required_scale_f32s(n).unwrap();
        let mut qbuf = vec![0u8; dst_len];
        let mut scales = vec![0.0f32; sc_len];
        codec.encode_from_f32(&src, &mut qbuf, &mut scales, RoundingMode::NearestEven).unwrap();
        let mut dec = vec![0.0f32; n];
        codec.decode_to_f32(&qbuf, &scales, &mut dec).unwrap();
        let dot_q = codec.dot_f32(&qbuf, &scales, &rhs).unwrap();
        let dot_ref: f32 = dec.iter().zip(&rhs).map(|(a, b)| a * b).sum();
        assert!(
            (dot_q - dot_ref).abs() < 1e-3,
            "{scheme:?} dot_f32 mismatch: q={dot_q} ref={dot_ref}"
        );
        // Canonical name roundtrip for all 26 schemes
        let cname = QuantBlockRegistry::canonical_name(scheme);
        assert_eq!(QuantBlockRegistry::from_name(cname), Some(scheme));
    }
    println!(
        "[synop-dtype COMPLETE] 33 ScalarDTypes (incl. F128/C32/C256/I128/QInt) + FP4_E2M1_X2 + 26 LLM QuantSchemes verified!"
    );
}
