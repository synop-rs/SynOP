//! Native CUDA NVRTC multi-DType kernels (zero FP32-only hardcoding):
//! - Native GPU cast across `F64/F32/F16/BF16/I64/I32/I16/I8/U64/U32/U16/U8/Bool`
//! - Native GPU N-D broadcast binary ops (`Add/Sub/Mul/Div/Max/Min`) for `F64`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U32`, `U16`, `U8`, `Bool`
//! - Native GPU typed `matmul` (`F64`, `F16` w/ F32 accum, `BF16` w/ F32 accum, `I64`, `I32`)
//! - Native GPU typed axis `sum` reduction (`F64`, `F16`, `BF16`, `I64`, `I32`)
//! - Native GPU fused dequant-GEMM for `NVFP4` (`16e + E4M3/F32 scale`), `MXFP4` (`32e + E8M0/F32 scale`), `NF4`, `BnbFp4`, and `HqqInt4`!

use std::sync::Arc;

use synop_dtype::{QuantScheme, ScalarDType};
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::tensor_core_cpu::{BinaryBroadcastOp, BroadcastPlan};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const CUDA_MULTI_DTYPE_SRC: &str = r#"
extern "C" {

// Exact IEEE-754 F16 <-> F32 & BF16 <-> F32 pure-integer device helpers (no headers needed)
__device__ __forceinline__ float d_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}
__device__ __forceinline__ unsigned short d_f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float d_f16_to_f32(unsigned short h) {
    unsigned int s = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int e = (h >> 10) & 0x1Fu;
    unsigned int m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return __uint_as_float(s);
        float v = ldexpf((float)m, -24);
        return (s != 0u) ? -v : v;
    }
    if (e == 31u) {
        return __uint_as_float(s | 0x7F800000u | (m << 13));
    }
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}
__device__ __forceinline__ unsigned short d_f32_to_f16(float x) {
    unsigned int u = __float_as_uint(x);
    unsigned int s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    unsigned int m = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (unsigned short)(s | 0x7C00u | (m != 0u ? 0x0200u : 0u));
    }
    if (e <= 0) {
        if (e < -10) return (unsigned short)s;
        m |= 0x00800000u;
        int sh = 14 - e;
        unsigned int half = 1u << (sh - 1);
        unsigned int q = m >> sh;
        unsigned int rem = m & ((1u << sh) - 1u);
        if (rem > half || (rem == half && (q & 1u))) q += 1u;
        return (unsigned short)(s | q);
    }
    if (e >= 31) return (unsigned short)(s | 0x7C00u);
    unsigned int q = m >> 13;
    unsigned int rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q += 1u;
        if (q == 0x0400u) { q = 0u; e += 1; if (e >= 31) return (unsigned short)(s | 0x7C00u); }
    }
    return (unsigned short)(s | ((unsigned int)e << 10) | q);
}

__device__ __forceinline__ float d_fp8_e4m3_to_f32(unsigned char v) {
    unsigned int sign = ((unsigned int)(v & 0x80u)) << 24;
    unsigned int exp = (v >> 3) & 0x0Fu;
    unsigned int mant = v & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float f = (float)mant * (1.0f / 512.0f);
        return sign ? -f : f;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e4m3(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax != ax) return (unsigned char)(sign | 0x7Fu);
    if (ax >= 448.0f) return (unsigned char)(sign | 0x7Eu);
    if (ax < (1.0f / 512.0f)) {
        return (unsigned char)(sign | ((unsigned int)rintf(ax * 512.0f) & 0x07u));
    }
    unsigned int abs_bits = __float_as_uint(ax);
    int exp = (int)((abs_bits >> 23) & 0xFFu) - 120;
    if (exp <= 0) {
        unsigned int q = (unsigned int)rintf(ax * 512.0f);
        return (q >= 8u) ? (unsigned char)(sign | (1u << 3)) : (unsigned char)(sign | (q & 0x07u));
    }
    unsigned int mant = (abs_bits >> 20) & 0x07u;
    unsigned int rem = abs_bits & 0xFFFFFu;
    unsigned int code = ((unsigned int)exp << 3) | mant;
    if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code += 1u;
    if (code > 0x7Eu) code = 0x7Eu;
    return (unsigned char)(sign | code);
}

__device__ __forceinline__ float d_fp8_e5m2_to_f32_fast(unsigned char v) {
    unsigned int sign = ((unsigned int)(v & 0x80u)) << 24;
    unsigned int exp = (v >> 2) & 0x1Fu;
    unsigned int mant = v & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float f = (float)mant * (1.0f / 65536.0f);
        return sign ? -f : f;
    }
    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (mant << 21));
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 21));
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e5m2(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    unsigned int abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return (unsigned char)(sign | 0x7Fu);
    if (abs_bits >= 0x47700000u) return (unsigned char)(sign | 0x7Cu);
    if (abs_bits < 0x38800000u) {
        float ax = fabsf(x);
        unsigned int q = (unsigned int)rintf(ax * 65536.0f);
        return (q >= 4u) ? (unsigned char)(sign | (1u << 2)) : (unsigned char)(sign | (q & 0x03u));
    }
    unsigned int exp = ((abs_bits >> 23) - 112u) << 2;
    unsigned int mant = (abs_bits >> 21) & 0x03u;
    unsigned int rem = abs_bits & 0x1FFFFFu;
    unsigned int code = exp | mant;
    if (rem > 0x100000u || (rem == 0x100000u && (code & 1u))) code += 1u;
    return (unsigned char)(sign | (code > 0x7Bu ? 0x7Bu : code));
}
__device__ __forceinline__ float d_fp8_e4m3fnuz_to_f32(unsigned char v) {
    if (v == 0x80u) return __uint_as_float(0x7FC00000u);
    unsigned int sign = ((unsigned int)(v & 0x80u)) << 24;
    unsigned int exp = (v >> 3) & 0x0Fu;
    unsigned int mant = v & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        float f = (float)mant * (1.0f / 1024.0f);
        return sign ? -f : f;
    }
    return __uint_as_float(sign | ((exp + 119u) << 23) | (mant << 20));
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e4m3fnuz(float x) {
    if (x != x) return 0x80u;
    float ax = fabsf(x);
    if (ax == 0.0f) return 0u;
    unsigned char sign = (x < 0.0f) ? 0x80u : 0u;
    if (ax >= 240.0f) return (unsigned char)(sign | 0x7Fu);
    if (ax < (1.0f / 128.0f)) {
        unsigned int q = (unsigned int)rintf(ax * 1024.0f);
        if (q == 0u) return 0u;
        return (q >= 8u) ? (unsigned char)(sign | (1u << 3)) : (unsigned char)(sign | (q & 0x07u));
    }
    unsigned int ab = __float_as_uint(ax);
    int exp = (int)((ab >> 23) & 0xFFu) - 119;
    unsigned int mant = (ab >> 20) & 0x07u;
    unsigned int rem = ab & 0xFFFFFu;
    unsigned int code = ((unsigned int)exp << 3) | mant;
    if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code += 1u;
    if (code > 0x7Fu) code = 0x7Fu;
    return (unsigned char)(sign | code);
}
__device__ __forceinline__ float d_fp8_e5m2fnuz_to_f32(unsigned char v) {
    if (v == 0x80u) return __uint_as_float(0x7FC00000u);
    unsigned int sign = ((unsigned int)(v & 0x80u)) << 24;
    unsigned int exp = (v >> 2) & 0x1Fu;
    unsigned int mant = v & 0x03u;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        float f = (float)mant * (1.0f / 131072.0f);
        return sign ? -f : f;
    }
    return __uint_as_float(sign | ((exp + 111u) << 23) | (mant << 21));
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e5m2fnuz(float x) {
    if (x != x) return 0x80u;
    float ax = fabsf(x);
    if (ax == 0.0f) return 0u;
    unsigned char sign = (x < 0.0f) ? 0x80u : 0u;
    if (ax >= 57344.0f) return (unsigned char)(sign | 0x7Fu);
    if (ax < (1.0f / 32768.0f)) {
        unsigned int q = (unsigned int)rintf(ax * 131072.0f);
        if (q == 0u) return 0u;
        return (q >= 4u) ? (unsigned char)(sign | (1u << 2)) : (unsigned char)(sign | (q & 0x03u));
    }
    unsigned int ab = __float_as_uint(ax);
    int exp = (int)((ab >> 23) & 0xFFu) - 111;
    unsigned int mant = (ab >> 21) & 0x03u;
    unsigned int rem = ab & 0x1FFFFFu;
    unsigned int code = ((unsigned int)exp << 2) | mant;
    if (rem > 0x100000u || (rem == 0x100000u && (code & 1u))) code += 1u;
    if (code > 0x7Fu) code = 0x7Fu;
    return (unsigned char)(sign | code);
}
__device__ __forceinline__ float d_fp8_e8m0_to_f32(unsigned char v) {
    if (v == 0xFFu) return __uint_as_float(0x7FC00000u);
    if (v == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float(((unsigned int)v) << 23);
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e8m0(float x) {
    if (x != x || x <= 0.0f) return 0xFFu;
    unsigned int ab = __float_as_uint(x);
    unsigned int e = (ab >> 23) & 0xFFu;
    return (e >= 0xFFu) ? 0xFEu : (unsigned char)e;
}
__device__ __forceinline__ float d_fp8_e5m3_to_f32(unsigned char v) {
    unsigned int exp = (v >> 3) & 0x1Fu;
    unsigned int mant = v & 0x07u;
    if (exp == 0u) return (float)mant * (1.0f / 131072.0f);
    if (exp == 31u && mant == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(((exp + 112u) << 23) | (mant << 20));
}
__device__ __forceinline__ unsigned char d_f32_to_fp8_e5m3(float x) {
    if (x != x) return 0xFFu;
    if (x <= 0.0f) return 0u;
    if (x >= 114688.0f) return 0xFEu;
    unsigned int ab = __float_as_uint(x);
    int exp = (int)((ab >> 23) & 0xFFu) - 112;
    if (exp <= 0) {
        unsigned int q = (unsigned int)rintf(x * 131072.0f);
        return (q >= 8u) ? (unsigned char)(1u << 3) : (unsigned char)(q & 0x07u);
    }
    unsigned int mant = (ab >> 20) & 0x07u;
    unsigned int code = ((unsigned int)exp << 3) | mant;
    return (code > 0xFEu) ? 0xFEu : (unsigned char)code;
}

// Type code mapping for generic device read/write:
// 0=Bool, 1=U8, 2=I8, 3=U16, 4=I16, 5=U32, 6=I32, 7=U64, 8=I64, 9=F16, 10=BF16, 11=F32, 12=F64,
// 13=F8E4M3FN, 14=F8E5M2, 15=F8E4M3FNUZ, 16=F8E5M2FNUZ, 17=F8E8M0FNU, 18=F8E5M3FNU,
// 19=C32, 20=BC32, 21=C64, 22=C128
__device__ __forceinline__ double d_read_as_f64(const unsigned char* buf, unsigned long long idx, unsigned int tc) {
    switch (tc) {
        case 0: return buf[idx] != 0 ? 1.0 : 0.0;
        case 1: return (double)buf[idx];
        case 2: return (double)((const signed char*)buf)[idx];
        case 3: return (double)((const unsigned short*)buf)[idx];
        case 4: return (double)((const short*)buf)[idx];
        case 5: return (double)((const unsigned int*)buf)[idx];
        case 6: return (double)((const int*)buf)[idx];
        case 7: return (double)((const unsigned long long*)buf)[idx];
        case 8: return (double)((const long long*)buf)[idx];
        case 9: return (double)d_f16_to_f32(((const unsigned short*)buf)[idx]);
        case 10: return (double)d_bf16_to_f32(((const unsigned short*)buf)[idx]);
        case 11: return (double)((const float*)buf)[idx];
        case 12: return ((const double*)buf)[idx];
        case 13: return (double)d_fp8_e4m3_to_f32(buf[idx]);
        case 14: return (double)d_fp8_e5m2_to_f32_fast(buf[idx]);
        case 15: return (double)d_fp8_e4m3fnuz_to_f32(buf[idx]);
        case 16: return (double)d_fp8_e5m2fnuz_to_f32(buf[idx]);
        case 17: return (double)d_fp8_e8m0_to_f32(buf[idx]);
        case 18: return (double)d_fp8_e5m3_to_f32(buf[idx]);
        case 19: return (double)d_f16_to_f32(((const unsigned short*)buf)[idx * 2ULL]);
        case 20: return (double)d_bf16_to_f32(((const unsigned short*)buf)[idx * 2ULL]);
        case 21: return (double)((const float*)buf)[idx * 2ULL];
        default: return ((const double*)buf)[idx * 2ULL];
    }
}

__device__ __forceinline__ void d_write_from_f64(unsigned char* buf, unsigned long long idx, unsigned int tc, double v) {
    switch (tc) {
        case 0: buf[idx] = (v != 0.0) ? 1u : 0u; break;
        case 1: buf[idx] = (unsigned char)v; break;
        case 2: ((signed char*)buf)[idx] = (signed char)v; break;
        case 3: ((unsigned short*)buf)[idx] = (unsigned short)v; break;
        case 4: ((short*)buf)[idx] = (short)v; break;
        case 5: ((unsigned int*)buf)[idx] = (unsigned int)v; break;
        case 6: ((int*)buf)[idx] = (int)v; break;
        case 7: ((unsigned long long*)buf)[idx] = (unsigned long long)v; break;
        case 8: ((long long*)buf)[idx] = (long long)v; break;
        case 9: ((unsigned short*)buf)[idx] = d_f32_to_f16((float)v); break;
        case 10: ((unsigned short*)buf)[idx] = d_f32_to_bf16((float)v); break;
        case 11: ((float*)buf)[idx] = (float)v; break;
        case 12: ((double*)buf)[idx] = v; break;
        case 13: buf[idx] = d_f32_to_fp8_e4m3((float)v); break;
        case 14: buf[idx] = d_f32_to_fp8_e5m2((float)v); break;
        case 15: buf[idx] = d_f32_to_fp8_e4m3fnuz((float)v); break;
        case 16: buf[idx] = d_f32_to_fp8_e5m2fnuz((float)v); break;
        case 17: buf[idx] = d_f32_to_fp8_e8m0((float)v); break;
        case 18: buf[idx] = d_f32_to_fp8_e5m3((float)v); break;
        case 19: {
            unsigned short* p = ((unsigned short*)buf) + idx * 2ULL;
            p[0] = d_f32_to_f16((float)v); p[1] = 0u; break;
        }
        case 20: {
            unsigned short* p = ((unsigned short*)buf) + idx * 2ULL;
            p[0] = d_f32_to_bf16((float)v); p[1] = 0u; break;
        }
        case 21: {
            float* p = ((float*)buf) + idx * 2ULL;
            p[0] = (float)v; p[1] = 0.0f; break;
        }
        default: {
            double* p = ((double*)buf) + idx * 2ULL;
            p[0] = v; p[1] = 0.0; break;
        }
    }
}

__global__ void synop_dt_cast(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    unsigned long long src_tc,
    unsigned long long dst_tc
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = d_read_as_f64(src, i, (unsigned int)src_tc);
    d_write_from_f64(dst, i, (unsigned int)dst_tc, v);
}

// Native N-D broadcast binary op on any of the 13 GPU scalar types (with exact i64 path for integers!)
__global__ void synop_dt_binary_bcast(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ out,
    const unsigned long long* __restrict__ meta,
    unsigned long long n,
    unsigned long long rank,
    unsigned long long op,
    unsigned long long tc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned long long tmp = idx;
    unsigned long long oa = 0, ob = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long coord = tmp % dim;
        tmp /= dim;
        oa += coord * meta[8 + d];
        ob += coord * meta[16 + d];
    }
    unsigned int t = (unsigned int)tc;
    if (t == 8u) { // exact I64 integer path
        long long av = ((const long long*)a)[oa];
        long long bv = ((const long long*)b)[ob];
        long long r = 0;
        if (op == 0) r = av + bv;
        else if (op == 1) r = av - bv;
        else if (op == 2) r = av * bv;
        else if (op == 3) r = (bv != 0) ? (av / bv) : 0;
        else if (op == 4) r = (av > bv) ? av : bv;
        else r = (av < bv) ? av : bv;
        ((long long*)out)[idx] = r;
        return;
    }
    if (t == 6u) { // exact I32 integer path
        int av = ((const int*)a)[oa];
        int bv = ((const int*)b)[ob];
        int r = 0;
        if (op == 0) r = av + bv;
        else if (op == 1) r = av - bv;
        else if (op == 2) r = av * bv;
        else if (op == 3) r = (bv != 0) ? (av / bv) : 0;
        else if (op == 4) r = (av > bv) ? av : bv;
        else r = (av < bv) ? av : bv;
        ((int*)out)[idx] = r;
        return;
    }
    double av = d_read_as_f64(a, oa, t);
    double bv = d_read_as_f64(b, ob, t);
    double r = 0.0;
    if (op == 0) r = av + bv;
    else if (op == 1) r = av - bv;
    else if (op == 2) r = av * bv;
    else if (op == 3) r = av / bv;
    else if (op == 4) r = (av > bv) ? av : bv;
    else r = (av < bv) ? av : bv;
    d_write_from_f64(out, idx, t, r);
}

// Native typed 2D MatMul on GPU: F64 (exact f64 accum), F16/BF16 (f32 accum), I64/I32 (exact int accum)
__global__ void synop_dt_matmul(
    const unsigned char* __restrict__ a,
    const unsigned char* __restrict__ b,
    unsigned char* __restrict__ c,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long trans_b,
    unsigned long long tc
) {
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = (unsigned long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    unsigned int t = (unsigned int)tc;
    if (t == 8u) {
        long long acc = 0;
        const long long* ap = (const long long*)a;
        const long long* bp = (const long long*)b;
        for (unsigned long long j = 0; j < k; ++j) {
            long long bv = (trans_b != 0) ? bp[col * k + j] : bp[j * n + col];
            acc += ap[row * k + j] * bv;
        }
        ((long long*)c)[row * n + col] = acc;
        return;
    }
    if (t == 6u) {
        int acc = 0;
        const int* ap = (const int*)a;
        const int* bp = (const int*)b;
        for (unsigned long long j = 0; j < k; ++j) {
            int bv = (trans_b != 0) ? bp[col * k + j] : bp[j * n + col];
            acc += ap[row * k + j] * bv;
        }
        ((int*)c)[row * n + col] = acc;
        return;
    }
    if (t == 12u) {
        double acc = 0.0;
        const double* ap = (const double*)a;
        const double* bp = (const double*)b;
        for (unsigned long long j = 0; j < k; ++j) {
            double bv = (trans_b != 0) ? bp[col * k + j] : bp[j * n + col];
            acc += ap[row * k + j] * bv;
        }
        ((double*)c)[row * n + col] = acc;
        return;
    }
    // F16 / BF16 / F32 -> F32 mixed-precision accumulator
    float acc = 0.0f;
    for (unsigned long long j = 0; j < k; ++j) {
        float av = (float)d_read_as_f64(a, row * k + j, t);
        unsigned long long bi = (trans_b != 0) ? (col * k + j) : (j * n + col);
        float bv = (float)d_read_as_f64(b, bi, t);
        acc += av * bv;
    }
    d_write_from_f64(c, row * n + col, t, (double)acc);
}

// Native typed axis sum/mean reduction
__global__ void synop_dt_reduce_axis(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long dim_sz,
    unsigned long long inner,
    unsigned long long is_mean,
    unsigned long long tc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    unsigned long long o = idx / inner;
    unsigned long long in_i = idx % inner;
    unsigned int t = (unsigned int)tc;
    if (t == 8u && is_mean == 0) {
        long long acc = 0;
        const long long* xp = (const long long*)x;
        for (unsigned long long d = 0; d < dim_sz; ++d) {
            acc += xp[(o * dim_sz + d) * inner + in_i];
        }
        ((long long*)out)[idx] = acc;
        return;
    }
    double acc = 0.0;
    for (unsigned long long d = 0; d < dim_sz; ++d) {
        acc += d_read_as_f64(x, (o * dim_sz + d) * inner + in_i, t);
    }
    if (is_mean != 0) acc /= (double)dim_sz;
    d_write_from_f64(out, idx, t, acc);
}

// Native GPU Fused Quantized MatMul (Y[m, n] = X_f32[m, k] @ W_q[n, k]^T) for:
// scheme_mode: 0=FP4_E2M1_NVFP4(blk=16, 1 scale), 1=FP4_E2M1_MXFP4(blk=32, 1 scale),
//              2=NF4(blk=64, 1 scale), 3=BnbFp4(blk=64, 1 scale), 4=HqqInt4(blk=64, 2 scales: s,z)
__device__ __forceinline__ float d_fp4_e2m1_lut(unsigned int nibble) {
    const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nibble & 0xFu];
}
__device__ __forceinline__ float d_nf4_lut(unsigned int nibble) {
    const float lut[16] = {
       -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
       -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };
    return lut[nibble & 0xFu];
}
__device__ __forceinline__ float d_bnb_fp4_lut(unsigned int nibble) {
    const float lut[16] = {
        0.0f, 0.0625f, 0.125f, 0.25f, 0.375f, 0.5f, 0.75f, 1.0f,
       -0.0f,-0.0625f,-0.125f,-0.25f,-0.375f,-0.5f,-0.75f,-1.0f
    };
    return lut[nibble & 0xFu];
}

__global__ void synop_dt_quant_matmul_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_q,
    const float* __restrict__ w_s,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long mode
) {
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = (unsigned long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) return;
    unsigned long long blk_e = (mode == 0) ? 16ULL : ((mode == 1) ? 32ULL : 64ULL);
    unsigned long long n_blks_row = k / blk_e;
    unsigned long long blk_bytes = blk_e / 2ULL;
    float acc = 0.0f;
    for (unsigned long long b = 0; b < n_blks_row; ++b) {
        unsigned long long g_blk = col * n_blks_row + b;
        const unsigned char* qb = w_q + g_blk * blk_bytes;
        const float* xr = x + row * k + b * blk_e;
        if (mode == 4) { // HqqInt4: interleaved [scale, zero]
            float s = w_s[2 * g_blk];
            float z = w_s[2 * g_blk + 1];
            for (unsigned long long j = 0; j < blk_bytes; ++j) {
                unsigned char byte = qb[j];
                acc += ((float)(byte & 0xFu) * s + z) * xr[2 * j];
                acc += ((float)(byte >> 4) * s + z) * xr[2 * j + 1];
            }
        } else {
            float s = w_s[g_blk] * ((mode == 0) ? w_s[n * n_blks_row] : 1.0f);
            for (unsigned long long j = 0; j < blk_bytes; ++j) {
                unsigned char byte = qb[j];
                // NF4 (mode==2) follows bitsandbytes MSB-first nibble packing: c0 = hi, c1 = lo
                unsigned int c0 = (mode == 2) ? (byte >> 4) : (byte & 0xFu);
                unsigned int c1 = (mode == 2) ? (byte & 0xFu) : (byte >> 4);
                float w0 = (mode <= 1) ? d_fp4_e2m1_lut(c0) : ((mode == 2) ? d_nf4_lut(c0) : d_bnb_fp4_lut(c0));
                float w1 = (mode <= 1) ? d_fp4_e2m1_lut(c1) : ((mode == 2) ? d_nf4_lut(c1) : d_bnb_fp4_lut(c1));
                acc += (w0 * s) * xr[2 * j] + (w1 * s) * xr[2 * j + 1];
            }
        }
    }
    y[row * n + col] = acc;
}

__device__ __forceinline__ float d_fp8_e5m2_to_f32(unsigned char bits) {
    unsigned int s = (bits >> 7) & 1u;
    unsigned int e = (bits >> 2) & 0x1Fu;
    unsigned int m = bits & 0x3u;
    if (e == 31u) return 0.0f;
    float val;
    if (e == 0u) {
        val = ldexpf((float)m, -16);
    } else {
        val = ldexpf(1.0f + (float)m * 0.25f, (int)e - 15);
    }
    return s ? -val : val;
}

// 16x16 shared-memory tiled fused FP8 (E4M3 or E5M2) dequant-GEMM: Y[M, N] = X[M, K] @ (scale * dequant(W_fp8[N, K]))^T
__global__ void synop_dt_fp8_gemm_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long is_e5m2,
    unsigned long long per_row_scale
) {
    __shared__ float sx[16][16];
    __shared__ float sw[16][16];
    unsigned long long row = (unsigned long long)blockIdx.y * 16ULL + threadIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * 16ULL + threadIdx.x;
    float acc = 0.0f;
    for (unsigned long long t = 0ULL; t < k; t += 16ULL) {
        unsigned long long kx = t + threadIdx.x;
        unsigned long long kw = t + threadIdx.y;
        sx[threadIdx.y][threadIdx.x] = (row < m && kx < k) ? x[row * k + kx] : 0.0f;
        if (col < n && kw < k) {
            unsigned char b = w_fp8[col * k + kw];
            sw[threadIdx.y][threadIdx.x] = is_e5m2 ? d_fp8_e5m2_to_f32(b) : d_fp8_e4m3_to_f32(b);
        } else {
            sw[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(sx[threadIdx.y][i], sw[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        float sc = per_row_scale ? row_scales[col] : row_scales[0];
        y[row * n + col] = acc * sc;
    }
}

__device__ __forceinline__ unsigned char d_f32_to_fp8_e4m3fn(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80U);
    float av = fabsf(v);
    if (isnan(av)) return sign | 0x7FU;
    if (av >= 448.0f) return sign | 0x7EU; // max finite E4M3FN = 448.0
    if (av < 0.0009765625f) return sign;   // < 2^-10 rounds to 0
    // Subnormal range: [2^-9, 2^-6) = [1/512, 1/64)
    if (av < 0.015625f) {
        int m = __float2int_rn(av * 512.0f);
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08U;
        return sign | (unsigned char)(m & 7);
    }
    unsigned int ab = __float_as_uint(av);
    int exp_unbiased = (int)((ab >> 23) & 0xFFU) - 127;
    int e_fp8 = exp_unbiased + 7; // in [1..15]
    unsigned int mant23 = ab & 0x7FFFFFU;
    // Round-to-nearest-even from 23-bit mantissa to 3-bit mantissa (shift 20)
    unsigned int m3 = mant23 >> 20;
    unsigned int rem = mant23 & 0xFFFFFU;
    if (rem > 0x80000U || (rem == 0x80000U && (m3 & 1U))) {
        m3 += 1U;
        if (m3 == 8U) {
            m3 = 0U;
            e_fp8 += 1;
        }
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && m3 == 7U)) {
        return sign | 0x7EU;
    }
    return sign | (unsigned char)((e_fp8 << 3) | (int)m3);
}

// Fast GPU F32 -> FP8 E4M3FN quantization with scalar inv_scale (x_fp8 = quant(x * inv_scale))
__global__ void synop_dt_f32_to_fp8_e4m3_scaled(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    unsigned long long inv_scale_bits
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx < n) {
        float inv_scale = __uint_as_float((unsigned int)inv_scale_bits);
        dst[idx] = d_f32_to_fp8_e4m3fn(src[idx] * inv_scale);
    }
}

// Fast GPU per-output-channel (column) scale epilogue: Y[r, c] *= scales[c]
__global__ void synop_dt_scale_cols_f32(
    float* __restrict__ y,
    const float* __restrict__ scales_n,
    unsigned long long m,
    unsigned long long n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    unsigned long long total = m * n;
    if (idx < total) {
        unsigned long long c = idx % n;
        y[idx] *= scales_n[c];
    }
}

} // extern "C"
"#;

fn compile_dt_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_MULTI_DTYPE_SRC.as_bytes(),
    )
}

/// Maps GPU-native scalar types to the NVRTC kernel type code (`0..=12`).
pub fn gpu_native_type_code(dt: ScalarDType) -> Option<u64> {
    match dt {
        ScalarDType::Bool => Some(0),
        ScalarDType::U8 => Some(1),
        ScalarDType::I8 => Some(2),
        ScalarDType::U16 => Some(3),
        ScalarDType::I16 => Some(4),
        ScalarDType::U32 => Some(5),
        ScalarDType::I32 => Some(6),
        ScalarDType::U64 => Some(7),
        ScalarDType::I64 => Some(8),
        ScalarDType::F16 => Some(9),
        ScalarDType::BF16 => Some(10),
        ScalarDType::F32 => Some(11),
        ScalarDType::F64 => Some(12),
        ScalarDType::F8E4M3FN => Some(13),
        ScalarDType::F8E5M2 => Some(14),
        ScalarDType::F8E4M3FNUZ => Some(15),
        ScalarDType::F8E5M2FNUZ => Some(16),
        ScalarDType::F8E8M0FNU => Some(17),
        ScalarDType::F8E5M3FNU => Some(18),
        ScalarDType::C32 => Some(19),
        ScalarDType::BC32 => Some(20),
        ScalarDType::C64 => Some(21),
        ScalarDType::C128 => Some(22),
        _ => None,
    }
}

pub fn cuda_cast_dense(
    ctx: &ComputeContext,
    src: &DenseTensor,
    target: ScalarDType,
) -> ComputeResult<Option<DenseTensor>> {
    let (Some(stc), Some(dtc)) = (gpu_native_type_code(src.dtype()), gpu_native_type_code(target)) else {
        return Ok(None);
    };
    let dims: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let out = DenseTensor::allocate(ctx, &dims, target)?;
    let n = src.numel();
    if n > 0 {
        let k = compile_dt_fn(ctx, "synop_dt_cast")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, stc, dtc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_binary_broadcast_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(a.dtype()) else {
        return Ok(None);
    };
    if a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument("cuda_binary_broadcast_typed expects pre-promoted matching dtypes"));
    }
    let out = DenseTensor::allocate(ctx, &plan.out_dims, a.dtype())?;
    let n = out.numel();
    if n > 0 {
        let mut meta = [0u64; 24];
        for d in 0..plan.rank {
            meta[d] = plan.out_shape[d] as u64;
            meta[8 + d] = plan.a_strides[d] as u64;
            meta[16 + d] = plan.b_strides[d] as u64;
        }
        let meta_t = DenseTensor::from_slice(ctx, &[24], &meta)?;
        let k = compile_dt_fn(ctx, "synop_dt_binary_bcast")?;
        let bufs: [&dyn DeviceBuffer; 4] = [a.buffer(), b.buffer(), out.buffer(), meta_t.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, plan.rank as u64, op as u64, tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_matmul_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    trans_b: bool,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(a.dtype()) else {
        return Ok(None);
    };
    if a.rank() != 2 || b.rank() != 2 || a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument("cuda_matmul_typed requires 2D tensors of matching dtype"));
    }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (n, kb) = if trans_b { (b.dims()[0], b.dims()[1]) } else { (b.dims()[1], b.dims()[0]) };
    if k != kb {
        return Err(ComputeError::InvalidArgument("matmul inner dimension mismatch"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], a.dtype())?;
    if m > 0 && n > 0 {
        let kern = compile_dt_fn(ctx, "synop_dt_matmul")?;
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        let grid = LaunchGrid {
            grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
            block: [16, 16, 1],
            shared_mem_bytes: 0,
            cluster_dims: [1, 1, 1],
            flags: 0,
        };
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                grid,
                &bufs,
                &[m as u64, k as u64, n as u64, u64::from(trans_b), tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_reduce_axis_typed(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(x.dtype()) else {
        return Ok(None);
    };
    if dim >= x.rank() {
        return Err(ComputeError::InvalidArgument("reduce dim out of bounds"));
    }
    let xd = x.dims();
    let outer: usize = xd[..dim].iter().product::<usize>().max(1);
    let dim_sz = xd[dim];
    let inner: usize = xd[dim + 1..x.rank()].iter().product::<usize>().max(1);
    let mut out_dims = Vec::new();
    for i in 0..x.rank() {
        if i == dim {
            if keepdim {
                out_dims.push(1i64);
            }
        } else {
            out_dims.push(xd[i] as i64);
        }
    }
    if out_dims.is_empty() {
        out_dims.push(1);
    }
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let total = outer * inner;
    if total > 0 {
        let kern = compile_dt_fn(ctx, "synop_dt_reduce_axis")?;
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[outer as u64, dim_sz as u64, inner as u64, u64::from(is_mean), tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

/// Native GPU fused quantized matmul for `NVFP4`, `MXFP4`, `NF4`, `BnbFp4`, and `HqqInt4`.
/// Returns `Ok(None)` for other schemes so Tier-3 universal fallback handles all 26 schemes.
pub fn cuda_quant_matmul_f32_native(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_quant: &DenseTensor,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(scheme) = w_quant.quant_scheme() else {
        return Ok(None);
    };
    let mode = match scheme {
        QuantScheme::Nvfp4E2M1 => 0u64,
        QuantScheme::Mxfp4E2M1 => 1u64,
        QuantScheme::Nf4 => 2u64,
        QuantScheme::BnbFp4 => 3u64,
        QuantScheme::HqqInt4 => 4u64,
        _ => return Ok(None),
    };
    let Some(sbuf) = w_quant.quant_scales_buf() else {
        return Ok(None);
    };
    let x_f32 = if x.dtype() == ScalarDType::F32 { x.clone() } else { x.cast(ctx, ScalarDType::F32)? };
    if x_f32.rank() != 2 || w_quant.rank() != 2 {
        return Err(ComputeError::InvalidArgument("quant_matmul requires 2D X[M,K] and W[N,K]"));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_quant.dims()[0], w_quant.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("quant_matmul K dimension mismatch"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_dt_fn(ctx, "synop_dt_quant_matmul_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x_f32.buffer(), w_quant.buffer(), sbuf, out.buffer()];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
        block: [16, 16, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[m as u64, n as u64, k as u64, mode]),
        &ctx.exec_ctx(),
    )?;
    Ok(Some(out))
}

/// Native GPU 16x16 shared-memory tiled fused FP8 (`E4M3` / `E5M2`) dequant-GEMM:
/// `Y[M, N] = X_f32[M, K] @ (scales * dequant_fp8(W_u8[N, K]))^T`.
pub fn cuda_fp8_gemm_f32_native(
    ctx: &ComputeContext,
    x_f32: &DenseTensor,
    w_fp8_bytes: &DenseTensor,
    scales_f32: &DenseTensor,
    is_e5m2: bool,
) -> ComputeResult<DenseTensor> {
    if x_f32.rank() != 2 || w_fp8_bytes.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_gemm_f32_native requires 2D X[M,K] and W_fp8[N,K]",
        ));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_fp8_bytes.dims()[0], w_fp8_bytes.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("cuda_fp8_gemm_f32_native K mismatch"));
    }
    let per_row_scale = u64::from(scales_f32.numel() == n);
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_dt_fn(ctx, "synop_dt_fp8_gemm_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        x_f32.buffer(),
        w_fp8_bytes.buffer(),
        scales_f32.buffer(),
        out.buffer(),
    ];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
        block: [16, 16, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &bufs,
            &[m as u64, n as u64, k as u64, u64::from(is_e5m2), per_row_scale],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// Native **Hopper / Ada / Blackwell Tensor Core FP8 GEMM** via `libcublasLt.so.12`:
/// `D[M, N] = (x_scale * X_fp8[M, K]) @ (w_scale * W_fp8[N, K])^T`.
///
/// - Requires `M, N, K` to be multiples of 16 and `arch_profile.supports_fp8_tensorcore`.
/// - Supports `E4M3 x E4M3`, `E4M3 x E5M2`, and `E5M2 x E4M3` with optional Hopper `FAST_ACCUM`.
/// - Outputs `ScalarDType::F32` or `ScalarDType::BF16`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_fp8_tensorcore_gemm_raw(
    ctx: &ComputeContext,
    x_fp8: &DenseTensor,
    w_fp8_t: &DenseTensor,
    x_dtype: ScalarDType,
    w_dtype: ScalarDType,
    out_dtype: ScalarDType,
    x_scale_dev: Option<&DenseTensor>,
    w_scale_dev: Option<&DenseTensor>,
    fast_accum: bool,
) -> ComputeResult<DenseTensor> {
    if x_fp8.rank() != 2 || w_fp8_t.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires 2D X[M,K] and W[N,K]",
        ));
    }
    let (m, k) = (x_fp8.dims()[0], x_fp8.dims()[1]);
    let (n, kw) = (w_fp8_t.dims()[0], w_fp8_t.dims()[1]);
    if m == 0 || n == 0 || k == 0 || k != kw || (m % 16 != 0) || (n % 16 != 0) || (k % 16 != 0) {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires non-empty matching K and M,N,K multiples of 16",
        ));
    }
    let dev = ctx.device_handle();
    if x_fp8.buffer().device() != dev || w_fp8_t.buffer().device() != dev {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires X and W on the same device",
        ));
    }
    if x_fp8.buffer().byte_len() < m * k || w_fp8_t.buffer().byte_len() < n * k {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw buffer byte length smaller than M*K or N*K",
        ));
    }
    if let Some(xs) = x_scale_dev {
        if xs.buffer().device() != dev || xs.buffer().byte_len() < 4 {
            return Err(ComputeError::InvalidArgument(
                "cuda_fp8_tensorcore_gemm_raw x_scale must be an f32 tensor on the same device",
            ));
        }
    }
    if let Some(ws) = w_scale_dev {
        if ws.buffer().device() != dev || ws.buffer().byte_len() < 4 {
            return Err(ComputeError::InvalidArgument(
                "cuda_fp8_tensorcore_gemm_raw w_scale must be an f32 tensor on the same device",
            ));
        }
    }
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], out_dtype)?;
    blas.gemm_row_major_fp8(
        ctx.stream().as_ref(),
        m,
        n,
        k,
        x_dtype,
        w_dtype,
        out_dtype,
        fast_accum,
        1.0,
        x_fp8.buffer(),
        w_fp8_t.buffer(),
        0.0,
        out.buffer(),
        x_scale_dev.map(|t| t.buffer()),
        w_scale_dev.map(|t| t.buffer()),
    )?;
    Ok(out)
}

/// High-throughput **FP8 Tensor Core Linear** (`F32` input -> GPU FP8 E4M3FN quant -> `cuBLASLt`
/// FP8 Tensor Core GEMM -> optional per-output-channel scale epilogue).
///
/// Automatically falls back to [`cuda_fp8_gemm_f32_native`] when dimensions are not 16-aligned
/// or when the GPU lacks FP8 Tensor Cores (SM < 89).
pub fn cuda_fp8_tensorcore_linear_f32(
    ctx: &ComputeContext,
    x_f32: &DenseTensor,
    w_fp8_bytes: &DenseTensor,
    scales_f32: &DenseTensor,
    is_e5m2: bool,
    x_absmax_hint: f32,
    fast_accum: bool,
) -> ComputeResult<DenseTensor> {
    if x_f32.rank() != 2 || w_fp8_bytes.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_linear_f32 requires 2D X[M,K] and W_fp8[N,K]",
        ));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_fp8_bytes.dims()[0], w_fp8_bytes.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("cuda_fp8_tensorcore_linear_f32 K mismatch"));
    }
    let prof = ctx.device().capabilities().arch_profile();
    if !prof.supports_fp8_tensorcore || ctx.cuda_blas().is_none() || (m % 16 != 0) || (n % 16 != 0) || (k % 16 != 0) {
        return cuda_fp8_gemm_f32_native(ctx, x_f32, w_fp8_bytes, scales_f32, is_e5m2);
    }

    // 1. Dynamic scalar scale for X_f32 -> FP8 E4M3FN (max representable = 448.0)
    let x_scale = (x_absmax_hint.max(1e-6) / 448.0f32).max(1e-6);
    let x_inv_scale = 1.0f32 / x_scale;
    let x_fp8 = DenseTensor::allocate(ctx, &[m as i64, k as i64], ScalarDType::F8E4M3FN)?;
    let q_kern = compile_dt_fn(ctx, "synop_dt_f32_to_fp8_e4m3_scaled")?;
    let total_x = m * k;
    let q_grid = LaunchGrid::new_1d(total_x.div_ceil(256) as u32, 256);
    let q_bufs: [&dyn DeviceBuffer; 2] = [x_f32.buffer(), x_fp8.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        q_kern.as_ref(),
        &KernelArgs::new(q_grid, &q_bufs, &[total_x as u64, x_inv_scale.to_bits() as u64]),
        &ctx.exec_ctx(),
    )?;

    // 2. cuBLASLt FP8 Tensor Core GEMM (E4M3 x E4M3 or E4M3 x E5M2)
    let x_scale_dev = DenseTensor::from_f32_slice(ctx, &[1], &[x_scale])?;
    let is_per_row = scales_f32.numel() == n;
    let one_dev = DenseTensor::from_f32_slice(ctx, &[1], &[1.0f32])?;
    let w_scale_dev = if is_per_row { &one_dev } else { scales_f32 };
    let w_dtype = if is_e5m2 { ScalarDType::F8E5M2 } else { ScalarDType::F8E4M3FN };
    let out = cuda_fp8_tensorcore_gemm_raw(
        ctx,
        &x_fp8,
        w_fp8_bytes,
        ScalarDType::F8E4M3FN,
        w_dtype,
        ScalarDType::F32,
        Some(&x_scale_dev),
        Some(w_scale_dev),
        fast_accum,
    )?;

    // 3. Apply per-output-channel scale epilogue on GPU when scales_f32 is [N]
    if is_per_row {
        let sc_kern = compile_dt_fn(ctx, "synop_dt_scale_cols_f32")?;
        let total_y = m * n;
        let sc_grid = LaunchGrid::new_1d(total_y.div_ceil(256) as u32, 256);
        let sc_bufs: [&dyn DeviceBuffer; 2] = [out.buffer(), scales_f32.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            sc_kern.as_ref(),
            &KernelArgs::new(sc_grid, &sc_bufs, &[m as u64, n as u64]),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(out)
}

/// Blackwell (SM100a / SM120a) native packed FP4 (`CUDA_R_4F_E2M1`) block-scaled Tensor Core GEMM
/// via `libcublasLt.so.12` (`CublasLtScaleMode::Vec16Ue4m3` for NVFP4 or `Vec32Ue8M0` for MXFP4).
#[allow(clippy::too_many_arguments)]
pub fn cuda_nvfp4_tensorcore_gemm_raw(
    ctx: &ComputeContext,
    a_fp4_packed: &DenseTensor,
    b_fp4_packed_t: &DenseTensor,
    a_scales_block: &DenseTensor,
    b_scales_block: &DenseTensor,
    m: usize,
    n: usize,
    k: usize,
    out_dtype: ScalarDType,
    scale_mode: synop_hal::CublasLtScaleMode,
) -> ComputeResult<DenseTensor> {
    let block = match scale_mode {
        synop_hal::CublasLtScaleMode::Vec16Ue4m3 => 16usize,
        synop_hal::CublasLtScaleMode::Vec32Ue8m0 => 32usize,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cuda_nvfp4_tensorcore_gemm_raw requires Vec16Ue4m3 or Vec32Ue8m0 scale mode",
            ));
        }
    };
    if m == 0 || n == 0 || k == 0 || (m % 16 != 0) || (n % 16 != 0) || (k % block != 0) {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw requires non-empty M,N multiples of 16 and K multiple of scale block",
        ));
    }
    let dev = ctx.device_handle();
    if a_fp4_packed.buffer().device() != dev
        || b_fp4_packed_t.buffer().device() != dev
        || a_scales_block.buffer().device() != dev
        || b_scales_block.buffer().device() != dev
    {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw requires all tensors on the same device",
        ));
    }
    if a_fp4_packed.buffer().byte_len() < m * (k / 2)
        || b_fp4_packed_t.buffer().byte_len() < n * (k / 2)
        || a_scales_block.buffer().byte_len() < m * (k / block)
        || b_scales_block.buffer().byte_len() < n * (k / block)
    {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw packed data or scale buffer too small for M,N,K",
        ));
    }
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], out_dtype)?;
    blas.gemm_row_major_fp4(
        ctx.stream().as_ref(),
        m,
        n,
        k,
        out_dtype,
        scale_mode,
        1.0,
        a_fp4_packed.buffer(),
        b_fp4_packed_t.buffer(),
        0.0,
        out.buffer(),
        a_scales_block.buffer(),
        b_scales_block.buffer(),
    )?;
    Ok(out)
}
