extern "C" {

// Extended FP8 variants (E5M2 / FNUZ / E8M0 / E5M3); BF16/F16/E4M3FN come from `common_ptx.cuh`.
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
        case 9: return (double)synop_f16_to_f32(((const unsigned short*)buf)[idx]);
        case 10: return (double)synop_bf16_to_f32(((const unsigned short*)buf)[idx]);
        case 11: return (double)((const float*)buf)[idx];
        case 12: return ((const double*)buf)[idx];
        case 13: return (double)synop_fp8_e4m3_to_f32(buf[idx]);
        case 14: return (double)d_fp8_e5m2_to_f32_fast(buf[idx]);
        case 15: return (double)d_fp8_e4m3fnuz_to_f32(buf[idx]);
        case 16: return (double)d_fp8_e5m2fnuz_to_f32(buf[idx]);
        case 17: return (double)d_fp8_e8m0_to_f32(buf[idx]);
        case 18: return (double)d_fp8_e5m3_to_f32(buf[idx]);
        case 19: return (double)synop_f16_to_f32(((const unsigned short*)buf)[idx * 2ULL]);
        case 20: return (double)synop_bf16_to_f32(((const unsigned short*)buf)[idx * 2ULL]);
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
        case 9: ((unsigned short*)buf)[idx] = synop_f32_to_f16_rn((float)v); break;
        case 10: ((unsigned short*)buf)[idx] = synop_f32_to_bf16_rn((float)v); break;
        case 11: ((float*)buf)[idx] = (float)v; break;
        case 12: ((double*)buf)[idx] = v; break;
        case 13: buf[idx] = synop_f32_to_fp8_e4m3_rn((float)v); break;
        case 14: buf[idx] = d_f32_to_fp8_e5m2((float)v); break;
        case 15: buf[idx] = d_f32_to_fp8_e4m3fnuz((float)v); break;
        case 16: buf[idx] = d_f32_to_fp8_e5m2fnuz((float)v); break;
        case 17: buf[idx] = d_f32_to_fp8_e8m0((float)v); break;
        case 18: buf[idx] = d_f32_to_fp8_e5m3((float)v); break;
        case 19: {
            unsigned short* p = ((unsigned short*)buf) + idx * 2ULL;
            p[0] = synop_f32_to_f16_rn((float)v); p[1] = 0u; break;
        }
        case 20: {
            unsigned short* p = ((unsigned short*)buf) + idx * 2ULL;
            p[0] = synop_f32_to_bf16_rn((float)v); p[1] = 0u; break;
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
            sw[threadIdx.y][threadIdx.x] = is_e5m2 ? d_fp8_e5m2_to_f32_fast(b) : synop_fp8_e4m3_to_f32(b);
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
        dst[idx] = synop_f32_to_fp8_e4m3_rn(src[idx] * inv_scale);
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

// Fast 16B-vectorized contiguous integer & F64 add kernels (zero meta H2D copy / sync!)
__global__ void synop_dt_add_i32_vec4(const int4* __restrict__ a, const int4* __restrict__ b, int4* __restrict__ out, unsigned long long n4) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n4) {
        int4 av = a[i], bv = b[i];
        out[i] = make_int4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    }
}

__global__ void synop_dt_add_i64_vec2(const longlong2* __restrict__ a, const longlong2* __restrict__ b, longlong2* __restrict__ out, unsigned long long n2) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n2) {
        longlong2 av = a[i], bv = b[i];
        out[i] = make_longlong2(av.x + bv.x, av.y + bv.y);
    }
}

__global__ void synop_dt_add_u8_vec16(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ out, unsigned long long n16) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n16) {
        uint4 av = a[i], bv = b[i];
        out[i] = make_uint4(
            __vadd4(av.x, bv.x),
            __vadd4(av.y, bv.y),
            __vadd4(av.z, bv.z),
            __vadd4(av.w, bv.w)
        );
    }
}

__global__ void synop_dt_add_f64_vec2(const double2* __restrict__ a, const double2* __restrict__ b, double2* __restrict__ out, unsigned long long n2) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n2) {
        double2 av = a[i], bv = b[i];
        out[i] = make_double2(av.x + bv.x, av.y + bv.y);
    }
}

// GPU FP4 (E2M1x2 packed) + Block Scale (UE4M3 blk=16 or UE8M0 blk=32) -> BF16 dequantizer
// Used on SM < 100 GPUs (Hopper H100 SM90 / Ada SM89 / Ampere SM80) to feed BF16 Tensor Core GEMM!
__device__ __forceinline__ float synop_e2m1_lut(unsigned int nib) {
    float mag;
    unsigned int m = nib & 7u;
    if (m == 0u) mag = 0.0f;
    else if (m == 1u) mag = 0.5f;
    else if (m == 2u) mag = 1.0f;
    else if (m == 3u) mag = 1.5f;
    else if (m == 4u) mag = 2.0f;
    else if (m == 5u) mag = 3.0f;
    else if (m == 6u) mag = 4.0f;
    else mag = 6.0f;
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ float synop_decode_fp4_scale(unsigned char b, unsigned int is_ue8m0) {
    if (is_ue8m0) {
        unsigned int bits = ((unsigned int)b) << 23;
        return __uint_as_float(bits);
    }
    unsigned int e = (b >> 3) & 0x0Fu;
    float mant = (float)(b & 0x07u) * 0.125f;
    if (e == 0u) return ldexpf(mant, -6);
    return ldexpf(1.0f + mant, (int)e - 7);
}

__global__ void synop_dequant_fp4_to_bf16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ scales,
    unsigned short* __restrict__ out_bf16,
    unsigned long long rows,
    unsigned long long k,
    unsigned long long blk,
    unsigned long long is_ue8m0
) {
    unsigned long long pair_idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long half_k = k >> 1;
    unsigned long long total_pairs = rows * half_k;
    if (pair_idx >= total_pairs) return;
    unsigned long long r = pair_idx / half_k;
    unsigned long long c2 = (pair_idx - r * half_k) << 1;
    unsigned long long k_blks = k / blk;
    unsigned char byte_val = packed[pair_idx];
    float sc = synop_decode_fp4_scale(scales[r * k_blks + (c2 / blk)], (unsigned int)is_ue8m0);
    float v0 = synop_e2m1_lut(byte_val & 0x0Fu) * sc;
    float v1 = synop_e2m1_lut((byte_val >> 4) & 0x0Fu) * sc;
    unsigned long long out_off = r * k + c2;
    out_bf16[out_off] = synop_f32_to_bf16_rn(v0);
    out_bf16[out_off + 1ULL] = synop_f32_to_bf16_rn(v1);
}

} // extern "C"
