"""`synop.dtype` — Foundation Layer numeric types, softfloat specs, quantization formats, and L0 Philox PRNG."""

from __future__ import annotations

from synop._core import dtype as _dt

DType = _dt.DType
FloatSpec = _dt.FloatSpec
QuantScheme = _dt.QuantScheme
StorageFormat = _dt.StorageFormat
PhiloxRng = _dt.PhiloxRng
RngDomain = _dt.RngDomain
pack_bitpacked1 = _dt.pack_bitpacked1
unpack_bitpacked1 = _dt.unpack_bitpacked1
quantize_block_f32 = _dt.quantize_block_f32
dequantize_block_f32 = _dt.dequantize_block_f32
surrogate_grad = _dt.surrogate_grad
compute_fp8_scale = _dt.compute_fp8_scale
compute_nvfp4_two_level_scales = _dt.compute_nvfp4_two_level_scales
reduce_amax_history = _dt.reduce_amax_history
cast_dense_bytes = _dt.cast_dense_bytes
encode_fp4_e2m1_x2 = _dt.encode_fp4_e2m1_x2
decode_fp4_e2m1_x2 = _dt.decode_fp4_e2m1_x2
get_quant_block_spec = _dt.get_quant_block_spec
validate_quant_inner_dim = _dt.validate_quant_inner_dim
read_dense_elem_c128 = _dt.read_dense_elem_c128
write_dense_elem_c128 = _dt.write_dense_elem_c128
custom_quant_exists = _dt.custom_quant_exists
iter_active_bits = _dt.iter_active_bits
philox4x32_block = _dt.philox4x32_block
float_spec_limits = _dt.float_spec_limits
dtype_category = _dt.dtype_category
classify_cast = _dt.classify_cast
validate_quant_slice = _dt.validate_quant_slice
quantized_dot_f32 = _dt.quantized_dot_f32
complex_mul_f64 = _dt.complex_mul_f64
dtype_codec_catalog = _dt.dtype_codec_catalog
turboquant_mse_roundtrip = _dt.turboquant_mse_roundtrip
turboquant_prod_inner_product = _dt.turboquant_prod_inner_product

# All 33 canonical ScalarDType singletons from Rust `synop_dtype::ScalarDType`
bool_ = _dt.bool_
u8 = _dt.u8
i8 = _dt.i8
u16 = _dt.u16
i16 = _dt.i16
u32 = _dt.u32
i32 = _dt.i32
u64 = _dt.u64
i64 = _dt.i64
u128 = _dt.u128
i128 = _dt.i128
qint8 = _dt.qint8
quint8 = _dt.quint8
qint32 = _dt.qint32
f16 = _dt.f16
bf16 = _dt.bf16
tf32 = _dt.tf32
f32 = _dt.f32
f64 = _dt.f64
f128 = _dt.f128
f8_e4m3fn = _dt.f8_e4m3fn
f8_e5m2 = _dt.f8_e5m2
f8_e4m3fnuz = _dt.f8_e4m3fnuz
f8_e5m2fnuz = _dt.f8_e5m2fnuz
f8_e8m0fnu = _dt.f8_e8m0fnu
f8_e5m3fnu = _dt.f8_e5m3fnu
f8_e3m4 = _dt.f8_e3m4
f8_e4m3 = _dt.f8_e4m3
f8_e4m3b11fnuz = _dt.f8_e4m3b11fnuz
bc32 = _dt.bc32
c32 = _dt.c32
c64 = _dt.c64
c128 = _dt.c128
c256 = _dt.c256

# PyTorch-ergonomic aliases
float16 = f16
bfloat16 = bf16
tfloat32 = tf32
float32 = f32
float64 = f64
float128 = f128
float8_e4m3fn = f8_e4m3fn
float8_e5m2 = f8_e5m2
float8_e4m3fnuz = f8_e4m3fnuz
float8_e5m2fnuz = f8_e5m2fnuz
float8_e8m0fnu = f8_e8m0fnu
float8_e5m3fnu = f8_e5m3fnu
float8_e3m4 = f8_e3m4
float8_e4m3 = f8_e4m3
float8_e4m3b11fnuz = f8_e4m3b11fnuz
int8 = i8
int16 = i16
int32 = i32
int64 = i64
int128 = i128
uint8 = u8
uint16 = u16
uint32 = u32
uint64 = u64
uint128 = u128
bcomplex32 = bc32
complex32 = c32
complex64 = c64
complex128 = c128
complex256 = c256

__all__ = [
    "DType",
    "FloatSpec",
    "QuantScheme",
    "StorageFormat",
    "PhiloxRng",
    "RngDomain",
    "pack_bitpacked1",
    "unpack_bitpacked1",
    "quantize_block_f32",
    "dequantize_block_f32",
    "surrogate_grad",
    "compute_fp8_scale",
    "compute_nvfp4_two_level_scales",
    "reduce_amax_history",
    "cast_dense_bytes",
    "encode_fp4_e2m1_x2",
    "decode_fp4_e2m1_x2",
    "get_quant_block_spec",
    "validate_quant_inner_dim",
    "read_dense_elem_c128",
    "write_dense_elem_c128",
    "custom_quant_exists",
    "iter_active_bits",
    "philox4x32_block",
    "float_spec_limits",
    "dtype_category",
    "classify_cast",
    "validate_quant_slice",
    "quantized_dot_f32",
    "complex_mul_f64",
    "dtype_codec_catalog",
    "turboquant_mse_roundtrip",
    "turboquant_prod_inner_product",
    "bool_",
    "u8",
    "i8",
    "u16",
    "i16",
    "u32",
    "i32",
    "u64",
    "i64",
    "u128",
    "i128",
    "qint8",
    "quint8",
    "qint32",
    "f16",
    "bf16",
    "tf32",
    "f32",
    "f64",
    "f128",
    "f8_e4m3fn",
    "f8_e5m2",
    "f8_e4m3fnuz",
    "f8_e5m2fnuz",
    "f8_e8m0fnu",
    "f8_e5m3fnu",
    "f8_e3m4",
    "f8_e4m3",
    "f8_e4m3b11fnuz",
    "c32",
    "c64",
    "c128",
    "c256",
    "float16",
    "bfloat16",
    "tfloat32",
    "float32",
    "float64",
    "float128",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
    "float8_e5m3fnu",
    "float8_e3m4",
    "float8_e4m3",
    "float8_e4m3b11fnuz",
    "int8",
    "int16",
    "int32",
    "int64",
    "int128",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "uint128",
    "complex32",
    "complex64",
    "complex128",
    "complex256",
]
