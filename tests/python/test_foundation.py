"""Foundation Layer Python tests (`synop.dtype` + `synop.opschema`)."""

from __future__ import annotations

import pytest

import synop
from synop import dtype, opschema


def test_all_33_scalar_dtypes_and_properties() -> None:
    all_dtypes = dtype.DType.all()
    assert len(all_dtypes) == 33
    assert len(set(all_dtypes)) == 33  # frozen + hashable

    assert dtype.f32 == dtype.float32 == synop.float32
    assert dtype.bf16 == dtype.bfloat16 == synop.bfloat16
    assert dtype.f32.byte_size == 4
    assert dtype.f32.is_floating and dtype.f32.is_signed
    assert dtype.f8_e4m3fn.is_float8 and dtype.f8_e4m3fn.byte_size == 1
    assert dtype.f8_e8m0fnu.is_scale_only and not dtype.f8_e8m0fnu.is_signed
    assert dtype.c128.is_complex and dtype.c128.real_component_dtype() == dtype.f64
    assert dtype.qint8.is_quantized_affine
    assert dtype.DType.from_name("bf16") == dtype.bf16
    assert dtype.DType.from_name("f128").byte_size == 16


def test_softfloat_spec_roundtrip_and_custom_spec() -> None:
    bf16_spec = dtype.bf16.float_spec()
    assert bf16_spec is not None
    assert bf16_spec.total_bits == 16
    assert bf16_spec.exp_bits == 8 and bf16_spec.mantissa_bits == 7
    raw = bf16_spec.encode_f32(1.5)
    assert bf16_spec.decode_f32(raw) == pytest.approx(1.5)

    # FP4 E2M1 sub-byte softfloat roundtrip
    fp4 = dtype.FloatSpec.fp4_e2m1fn()
    assert fp4.total_bits == 4 and fp4.is_sub_byte
    encoded = fp4.encode_slice([-6.0, -1.5, 0.0, 1.5, 6.0])
    decoded = fp4.decode_slice(encoded)
    assert decoded == pytest.approx([-6.0, -1.5, 0.0, 1.5, 6.0])

    # Custom 10-attribute FloatSpec validation
    custom = dtype.FloatSpec(exp_bits=5, mantissa_bits=4, bias=15)
    assert custom.total_bits == 10
    assert custom.decode_f32(custom.encode_f32(2.25)) == pytest.approx(2.25)


def test_all_26_quant_schemes_and_storage_formats() -> None:
    schemes = dtype.QuantScheme.all()
    assert len(schemes) == 26
    assert len(set(schemes)) == 26

    q4k = dtype.QuantScheme.from_name("gguf_q4_k")
    assert q4k.block_elements == 256
    assert q4k.data_block_bytes == 144

    mxfp4 = dtype.StorageFormat.mxfp4()
    assert not mxfp4.is_byte_addressable
    assert mxfp4.checked_byte_size(64) == 32  # 2 blocks of 16B payload

    nvfp4 = dtype.StorageFormat.nvfp4()
    assert nvfp4.checked_byte_size(32) == 16

    bp1 = dtype.StorageFormat.bit_packed1()
    assert bp1.logical_elem_bits == 1
    assert bp1.checked_byte_size(64) == 8

    dense_f32 = dtype.StorageFormat.dense(dtype.f32)
    assert dense_f32.is_byte_addressable
    assert dense_f32.checked_byte_size(100) == 400


def test_philox_rng_determinism_and_domain_separation() -> None:
    r1 = dtype.PhiloxRng(42, dtype.RngDomain.WEIGHT_INIT)
    r2 = dtype.PhiloxRng(42, dtype.RngDomain.WEIGHT_INIT)
    r_diff_domain = dtype.PhiloxRng(42, dtype.RngDomain.DIFFUSION_STEP)

    seq1 = [r1.next_u64() for _ in range(8)]
    seq2 = [r2.next_u64() for _ in range(8)]
    seq_other = [r_diff_domain.next_u64() for _ in range(8)]
    assert seq1 == seq2
    assert seq1 != seq_other

    # Open (0, 1) strict bounds + unbiased bounded + Fisher-Yates shuffle
    for _ in range(64):
        u = r1.next_open01_f64()
        assert 0.0 < u < 1.0
        b = r1.next_bounded_u32(7)
        assert 0 <= b < 7
        rad = r1.next_rademacher_f64()
        assert rad in (-1.0, 1.0)

    perm = r1.shuffle_indices(16)
    assert sorted(perm) == list(range(16))

    # Independent fork streams
    f1 = r1.fork(1)
    f2 = r1.fork(2)
    assert f1.next_u64() != f2.next_u64()


def test_live_opschema_table_matches_generated_63_ops() -> None:
    ops = opschema.list_ops()
    assert len(ops) == opschema.CORE_OP_COUNT == 63

    mm = opschema.get_op(int(opschema.OpCode.MATMUL))
    assert mm.name == "matmul"
    assert mm.arity_in == 2 and mm.arity_out == 1
    assert opschema.get_op_by_name("matmul").opcode == mm.opcode

    # Verify GATE-07 FP32_COORD_REQUIRED enforcement on 3DGS / NeRF / Deformable ops
    gs = opschema.get_op(int(opschema.OpCode.GAUSSIAN_SPLAT_RASTERIZE))
    assert gs.requires_fp32_coords
    assert gs.has_flag(int(opschema.OpFlags.FP32_COORD_REQUIRED))

    nerf = opschema.get_op(int(opschema.OpCode.NERF_VOLUME_RENDER))
    assert nerf.requires_fp32_coords
