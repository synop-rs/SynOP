//! CUDA NVRTC kernels and launchers for general N-D tensor manipulation (`flip`, `roll`, `pad_nd`).

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const TENSOR_MANIP_CUDA_SRC: &str = r#"
extern "C" {

// 1. Flip N-D (32-bit div/mod)
__global__ void synop_flip_nd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long numel_u,
    unsigned long long flip_mask,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int dims[8] = {(unsigned int)d0, (unsigned int)d1, (unsigned int)d2, (unsigned int)d3,
                            (unsigned int)d4, (unsigned int)d5, (unsigned int)d6, (unsigned int)d7};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int stride = 1U;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int dim = dims[i];
        unsigned int q = rem / dim;
        unsigned int c = rem - q * dim;
        rem = q;
        if ((flip_mask >> i) & 1ULL) c = (dim - 1U) - c;
        src_idx += c * stride;
        stride *= dim;
    }
    dst[idx] = src[src_idx];
}

// 2. Roll along a single dim (32-bit div/mod)
__global__ void synop_roll_dim_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long numel_u,
    unsigned long long inner_u,
    unsigned long long dim_len_u,
    unsigned long long shift_pos_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int inner = (unsigned int)inner_u;
    unsigned int dim_len = (unsigned int)dim_len_u;
    unsigned int tmp = idx / inner;
    unsigned int in_off = idx - tmp * inner;
    unsigned int outer = tmp / dim_len;
    unsigned int c = tmp - outer * dim_len;
    unsigned int src_c = (c + dim_len - (unsigned int)shift_pos_u) % dim_len;
    dst[idx] = src[(outer * dim_len + src_c) * inner + in_off];
}

// 3a. Zero-division 3D-grid spatial NCHW pad
__global__ void synop_pad_nchw_3d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long nc_u,
    unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long pt_u, unsigned long long pl_u,
    unsigned long long val_bits
) {
    unsigned int ow = (unsigned int)ow_u, oh = (unsigned int)oh_u;
    unsigned int ox = blockIdx.x * 32U + threadIdx.x;
    unsigned int oy = blockIdx.y * 8U + threadIdx.y;
    unsigned int ch = blockIdx.z;
    if (ox >= ow || oy >= oh || ch >= (unsigned int)nc_u) return;
    unsigned int iw = (unsigned int)iw_u, ih = (unsigned int)ih_u;
    unsigned int pl = (unsigned int)pl_u, pt = (unsigned int)pt_u;
    unsigned int rx = ox - pl;
    unsigned int ry = oy - pt;
    float v = (ox >= pl && rx < iw && oy >= pt && ry < ih)
        ? src[((unsigned long long)ch * (unsigned long long)ih + (unsigned long long)ry) * (unsigned long long)iw + (unsigned long long)rx]
        : __uint_as_float((unsigned int)val_bits);
    dst[((unsigned long long)ch * (unsigned long long)oh + (unsigned long long)oy) * (unsigned long long)ow + (unsigned long long)ox] = v;
}

// 3b. Constant N-D pad (up to 4D, 32-bit div/mod)
__global__ void synop_pad_4d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long out_numel_u,
    unsigned long long val_bits,
    unsigned long long id0, unsigned long long id1, unsigned long long id2, unsigned long long id3,
    unsigned long long od0, unsigned long long od1, unsigned long long od2, unsigned long long od3,
    unsigned long long pb0, unsigned long long pb1, unsigned long long pb2, unsigned long long pb3
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)out_numel_u) return;
    unsigned int in_d[4] = {(unsigned int)id0, (unsigned int)id1, (unsigned int)id2, (unsigned int)id3};
    unsigned int out_d[4] = {(unsigned int)od0, (unsigned int)od1, (unsigned int)od2, (unsigned int)od3};
    unsigned int pb[4] = {(unsigned int)pb0, (unsigned int)pb1, (unsigned int)pb2, (unsigned int)pb3};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int src_stride = 1U;
    bool in_bounds = true;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int q = rem / out_d[i];
        unsigned int c = rem - q * out_d[i];
        rem = q;
        unsigned int rel = c - pb[i];
        if (c < pb[i] || rel >= in_d[i]) {
            in_bounds = false;
        } else {
            src_idx += rel * src_stride;
        }
        src_stride *= in_d[i];
    }
    dst[idx] = in_bounds ? src[src_idx] : __uint_as_float((unsigned int)val_bits);
}

// 4a. 16-byte vectorized scalar elementwise op (`uint4`):
// dtype_code: 0=F32, 1=BF16, 2=F16, 3=FP8_E4M3, 4=F64, 5=I64, 6=I32, 7=I16, 8=I8, 9=U8, 10=Bool
__device__ __forceinline__ float synop_apply_scalar(float x, float s, unsigned long long op_code) {
    if (op_code == 0ULL) return x + s;
    if (op_code == 1ULL) return x - s;
    if (op_code == 2ULL) return s - x;
    if (op_code == 3ULL) return x * s;
    if (op_code == 4ULL) return x / s;
    if (op_code == 5ULL) return s / x;
    return powf(x, s);
}

__device__ __forceinline__ double synop_apply_scalar_f64(double x, double s, unsigned long long op_code) {
    if (op_code == 0ULL) return x + s;
    if (op_code == 1ULL) return x - s;
    if (op_code == 2ULL) return s - x;
    if (op_code == 3ULL) return x * s;
    if (op_code == 4ULL) return x / s;
    if (op_code == 5ULL) return s / x;
    return pow(x, s);
}

__device__ __forceinline__ long long synop_apply_scalar_i64(long long v, long long s, unsigned long long op_code) {
    if (op_code == 0ULL) return v + s;
    if (op_code == 1ULL) return v - s;
    if (op_code == 2ULL) return s - v;
    if (op_code == 3ULL) return v * s;
    if (op_code == 4ULL) return (s != 0LL) ? (v / s) : 0LL;
    if (op_code == 5ULL) return (v != 0LL) ? (s / v) : 0LL;
    return (long long)pow((double)v, (double)s);
}

__global__ void synop_scalar_op_vec16(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    unsigned long long n_vec_u,
    unsigned long long op_code,
    unsigned long long scalar_bits,
    unsigned long long dtype_code_u
) {
    unsigned int vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= (unsigned int)n_vec_u) return;
    unsigned int dt = (unsigned int)dtype_code_u;
    float s = __uint_as_float((unsigned int)scalar_bits);
    uint4 v = src[vid];
    uint4 o;
    if (dt == 0U) {
        float4 f = *reinterpret_cast<const float4*>(&v);
        float4 r;
        r.x = synop_apply_scalar(f.x, s, op_code);
        r.y = synop_apply_scalar(f.y, s, op_code);
        r.z = synop_apply_scalar(f.z, s, op_code);
        r.w = synop_apply_scalar(f.w, s, op_code);
        o = *reinterpret_cast<const uint4*>(&r);
    } else if (dt == 1U || dt == 2U) {
        unsigned short in_h[8];
        unsigned short out_h[8];
        *reinterpret_cast<uint4*>(in_h) = v;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = (dt == 1U) ? synop_bf16_to_f32(in_h[i]) : synop_f16_to_f32(in_h[i]);
            float r = synop_apply_scalar(x, s, op_code);
            out_h[i] = (dt == 1U) ? synop_f32_to_bf16_rn(r) : synop_f32_to_f16_rn(r);
        }
        o = *reinterpret_cast<const uint4*>(out_h);
    } else if (dt == 3U) {
        unsigned char in_b[16];
        unsigned char out_b[16];
        *reinterpret_cast<uint4*>(in_b) = v;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float r = synop_apply_scalar(synop_fp8_e4m3_to_f32(in_b[i]), s, op_code);
            out_b[i] = synop_f32_to_fp8_e4m3_rn(r);
        }
        o = *reinterpret_cast<const uint4*>(out_b);
    } else if (dt == 4U) {
        double in_d[2];
        double out_d[2];
        *reinterpret_cast<uint4*>(in_d) = v;
        double sd = (double)s;
        out_d[0] = synop_apply_scalar_f64(in_d[0], sd, op_code);
        out_d[1] = synop_apply_scalar_f64(in_d[1], sd, op_code);
        o = *reinterpret_cast<const uint4*>(out_d);
    } else if (dt == 5U) {
        long long in_i[2];
        long long out_i[2];
        *reinterpret_cast<uint4*>(in_i) = v;
        long long si = (long long)s;
        out_i[0] = synop_apply_scalar_i64(in_i[0], si, op_code);
        out_i[1] = synop_apply_scalar_i64(in_i[1], si, op_code);
        o = *reinterpret_cast<const uint4*>(out_i);
    } else if (dt == 6U) {
        int in_i[4], out_i[4];
        *reinterpret_cast<uint4*>(in_i) = v;
        int si = (int)s;
        if (op_code == 3ULL) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) out_i[i] = in_i[i] * si;
        } else if (op_code == 0ULL) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) out_i[i] = in_i[i] + si;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) out_i[i] = (int)synop_apply_scalar_i64((long long)in_i[i], (long long)si, op_code);
        }
        o = *reinterpret_cast<const uint4*>(out_i);
    } else if (dt == 7U) {
        short in_i[8], out_i[8];
        *reinterpret_cast<uint4*>(in_i) = v;
        int si = (int)s;
        if (op_code == 3ULL) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_i[i] = (short)(in_i[i] * si);
        } else if (op_code == 0ULL) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_i[i] = (short)(in_i[i] + si);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_i[i] = (short)synop_apply_scalar_i64((long long)in_i[i], (long long)si, op_code);
        }
        o = *reinterpret_cast<const uint4*>(out_i);
    } else if (dt == 8U) {
        signed char in_i[16], out_i[16];
        *reinterpret_cast<uint4*>(in_i) = v;
        int si = (int)s;
        if (op_code == 3ULL) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (signed char)((int)in_i[i] * si);
        } else if (op_code == 0ULL) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (signed char)((int)in_i[i] + si);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (signed char)synop_apply_scalar_i64((long long)in_i[i], (long long)si, op_code);
        }
        o = *reinterpret_cast<const uint4*>(out_i);
    } else if (dt == 9U) {
        unsigned char in_i[16], out_i[16];
        *reinterpret_cast<uint4*>(in_i) = v;
        int si = (int)s;
        if (op_code == 3ULL) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (unsigned char)((int)in_i[i] * si);
        } else if (op_code == 0ULL) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (unsigned char)((int)in_i[i] + si);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) out_i[i] = (unsigned char)synop_apply_scalar_i64((long long)in_i[i], (long long)si, op_code);
        }
        o = *reinterpret_cast<const uint4*>(out_i);
    } else if (dt == 10U) {
        unsigned char in_b[16];
        unsigned char out_b[16];
        *reinterpret_cast<uint4*>(in_b) = v;
        unsigned char sb = (s != 0.0f) ? 1U : 0U;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned char b = (in_b[i] != 0U) ? 1U : 0U;
            out_b[i] = (op_code == 3ULL) ? (b & sb) : ((op_code == 0ULL) ? (b | sb) : (b ^ sb));
        }
        o = *reinterpret_cast<const uint4*>(out_b);
    } else if (dt == 11U) {
        unsigned short in_u[8], out_u[8];
        *reinterpret_cast<uint4*>(in_u) = v;
        long long si = (long long)s;
        #pragma unroll
        for (int i = 0; i < 8; ++i) out_u[i] = (unsigned short)synop_apply_scalar_i64((long long)in_u[i], si, op_code);
        o = *reinterpret_cast<const uint4*>(out_u);
    } else if (dt == 12U) {
        unsigned int in_u[4], out_u[4];
        *reinterpret_cast<uint4*>(in_u) = v;
        long long si = (long long)s;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out_u[i] = (unsigned int)synop_apply_scalar_i64((long long)in_u[i], si, op_code);
        o = *reinterpret_cast<const uint4*>(out_u);
    } else if (dt == 13U) {
        unsigned long long in_u[2], out_u[2];
        *reinterpret_cast<uint4*>(in_u) = v;
        long long si = (long long)s;
        out_u[0] = (unsigned long long)synop_apply_scalar_i64((long long)in_u[0], si, op_code);
        out_u[1] = (unsigned long long)synop_apply_scalar_i64((long long)in_u[1], si, op_code);
        o = *reinterpret_cast<const uint4*>(out_u);
    } else if (dt == 19U || dt == 20U) {
        // C32 (2x F16) or BC32 (2x BF16): 4 complex elements = 8 halves per uint4
        unsigned short in_h[8], out_h[8];
        *reinterpret_cast<uint4*>(in_h) = v;
        bool is_bf = (dt == 20U);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float re = is_bf ? synop_bf16_to_f32(in_h[2 * i]) : synop_f16_to_f32(in_h[2 * i]);
            float im = is_bf ? synop_bf16_to_f32(in_h[2 * i + 1]) : synop_f16_to_f32(in_h[2 * i + 1]);
            float ore = synop_apply_scalar(re, s, op_code);
            float oim = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar(im, s, op_code) : im;
            out_h[2 * i] = is_bf ? synop_f32_to_bf16_rn(ore) : synop_f32_to_f16_rn(ore);
            out_h[2 * i + 1] = is_bf ? synop_f32_to_bf16_rn(oim) : synop_f32_to_f16_rn(oim);
        }
        o = *reinterpret_cast<const uint4*>(out_h);
    } else if (dt == 21U) {
        // C64 (2x F32): 2 complex elements per uint4
        float4 f = *reinterpret_cast<const float4*>(&v);
        float4 r;
        r.x = synop_apply_scalar(f.x, s, op_code);
        r.y = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar(f.y, s, op_code) : f.y;
        r.z = synop_apply_scalar(f.z, s, op_code);
        r.w = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar(f.w, s, op_code) : f.w;
        o = *reinterpret_cast<const uint4*>(&r);
    } else {
        // C128 (2x F64): 1 complex element per uint4
        double d[2], od[2];
        *reinterpret_cast<uint4*>(d) = v;
        double sd = (double)s;
        od[0] = synop_apply_scalar_f64(d[0], sd, op_code);
        od[1] = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar_f64(d[1], sd, op_code) : d[1];
        o = *reinterpret_cast<const uint4*>(od);
    }
    dst[vid] = o;
}

// 4b. Native typed scalar elementwise op tail / unaligned (all 11 dtypes)
__global__ void synop_scalar_op_typed(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long numel_u,
    unsigned long long op_code,
    unsigned long long scalar_bits,
    unsigned long long dtype_code_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int dt = (unsigned int)dtype_code_u;
    float s = __uint_as_float((unsigned int)scalar_bits);
    if (dt <= 3U) {
        float x = synop_load_typed(src, (unsigned long long)idx, dt);
        synop_store_typed(dst, (unsigned long long)idx, synop_apply_scalar(x, s, op_code), dt);
    } else if (dt == 4U) {
        ((double*)dst)[idx] = synop_apply_scalar_f64(((const double*)src)[idx], (double)s, op_code);
    } else if (dt == 5U) {
        ((long long*)dst)[idx] = synop_apply_scalar_i64(((const long long*)src)[idx], (long long)s, op_code);
    } else if (dt == 6U) {
        ((int*)dst)[idx] = (int)synop_apply_scalar_i64((long long)((const int*)src)[idx], (long long)s, op_code);
    } else if (dt == 7U) {
        ((short*)dst)[idx] = (short)synop_apply_scalar_i64((long long)((const short*)src)[idx], (long long)s, op_code);
    } else if (dt == 8U) {
        ((signed char*)dst)[idx] = (signed char)synop_apply_scalar_i64((long long)((const signed char*)src)[idx], (long long)s, op_code);
    } else if (dt == 9U) {
        ((unsigned char*)dst)[idx] = (unsigned char)synop_apply_scalar_i64((long long)((const unsigned char*)src)[idx], (long long)s, op_code);
    } else if (dt == 10U) {
        unsigned char b = (((const unsigned char*)src)[idx] != 0U) ? 1U : 0U;
        unsigned char sb = (s != 0.0f) ? 1U : 0U;
        ((unsigned char*)dst)[idx] = (op_code == 3ULL) ? (b & sb) : ((op_code == 0ULL) ? (b | sb) : (b ^ sb));
    } else if (dt == 11U) {
        ((unsigned short*)dst)[idx] = (unsigned short)synop_apply_scalar_i64((long long)((const unsigned short*)src)[idx], (long long)s, op_code);
    } else if (dt == 12U) {
        ((unsigned int*)dst)[idx] = (unsigned int)synop_apply_scalar_i64((long long)((const unsigned int*)src)[idx], (long long)s, op_code);
    } else if (dt == 13U) {
        ((unsigned long long*)dst)[idx] = (unsigned long long)synop_apply_scalar_i64((long long)((const unsigned long long*)src)[idx], (long long)s, op_code);
    } else if (dt == 19U || dt == 20U) {
        const unsigned short* sp = ((const unsigned short*)src) + idx * 2ULL;
        unsigned short* dp = ((unsigned short*)dst) + idx * 2ULL;
        bool is_bf = (dt == 20U);
        float re = is_bf ? synop_bf16_to_f32(sp[0]) : synop_f16_to_f32(sp[0]);
        float im = is_bf ? synop_bf16_to_f32(sp[1]) : synop_f16_to_f32(sp[1]);
        float ore = synop_apply_scalar(re, s, op_code);
        float oim = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar(im, s, op_code) : im;
        dp[0] = is_bf ? synop_f32_to_bf16_rn(ore) : synop_f32_to_f16_rn(ore);
        dp[1] = is_bf ? synop_f32_to_bf16_rn(oim) : synop_f32_to_f16_rn(oim);
    } else if (dt == 21U) {
        const float* sp = ((const float*)src) + idx * 2ULL;
        float* dp = ((float*)dst) + idx * 2ULL;
        dp[0] = synop_apply_scalar(sp[0], s, op_code);
        dp[1] = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar(sp[1], s, op_code) : sp[1];
    } else {
        const double* sp = ((const double*)src) + idx * 2ULL;
        double* dp = ((double*)dst) + idx * 2ULL;
        double sd = (double)s;
        dp[0] = synop_apply_scalar_f64(sp[0], sd, op_code);
        dp[1] = (op_code == 3ULL || op_code == 4ULL) ? synop_apply_scalar_f64(sp[1], sd, op_code) : sp[1];
    }
}

// 4c. GPU-native all() / any() reduction across any 1B/2B/4B/8B dtype (16B uint4 vectorized fast path!)
__global__ void synop_reduce_all_any_gpu(
    const unsigned char* __restrict__ src,
    unsigned int* __restrict__ out_flag,
    unsigned long long numel_u,
    unsigned long long elem_bytes_u,
    unsigned long long is_all_u
) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int eb = (unsigned int)elem_bytes_u;
    int is_all = (int)is_all_u;
    unsigned int local_hit = 0U;

    // 16-byte uint4 vectorized fast path for 1-byte (Bool/U8/I8) aligned buffers
    if (eb == 1U && (numel_u & 15ULL) == 0ULL) {
        unsigned long long n_vec = numel_u >> 4;
        const uint4* vsrc = (const uint4*)src;
        for (unsigned long long vi = tid; vi < n_vec; vi += stride) {
            uint4 v = vsrc[vi];
            if (!is_all) {
                if ((v.x | v.y | v.z | v.w) != 0U) { local_hit = 1U; break; }
            } else {
                // Check if any of the 16 bytes is 0 using SWAR zero-byte detection!
                auto has_zero = [](unsigned int x) -> bool {
                    return (((x - 0x01010101U) & ~x) & 0x80808080U) != 0U;
                };
                if (has_zero(v.x) || has_zero(v.y) || has_zero(v.z) || has_zero(v.w)) {
                    local_hit = 1U; break;
                }
            }
        }
    } else {
        for (unsigned long long i = tid; i < numel_u; i += stride) {
            bool nz = false;
            if (eb == 1U) nz = (src[i] != 0U);
            else if (eb == 2U) nz = ((((const unsigned short*)src)[i] & 0x7FFFU) != 0U);
            else if (eb == 4U) nz = (((const unsigned int*)src)[i] != 0U);
            else nz = (((const unsigned long long*)src)[i] != 0ULL);
            if (is_all ? !nz : nz) {
                local_hit = 1U;
                break;
            }
        }
    }
    if (__any_sync(0xFFFFFFFFU, local_hit != 0U)) {
        if ((threadIdx.x & 31U) == 0U) {
            atomicOr(out_flag, 1U);
        }
    }
}

// 5a. Fast 2D repeat with 16-byte `uint4` vectorized copies (when row byte size % 16 == 0)
__global__ void synop_repeat_2d_vec16(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    unsigned long long in_h_u,
    unsigned long long in_w_vec_u,
    unsigned long long out_h_u,
    unsigned long long out_w_vec_u
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int out_w = (unsigned int)out_w_vec_u;
    unsigned int out_h = (unsigned int)out_h_u;
    if (col >= out_w || row >= out_h) return;
    unsigned int sr = row % (unsigned int)in_h_u;
    unsigned int sc = col % (unsigned int)in_w_vec_u;
    dst[(unsigned long long)row * out_w + col] = src[(unsigned long long)sr * (unsigned int)in_w_vec_u + sc];
}

// 5. Repeat N-D (up to 6D, 32-bit div/mod, elem_bytes = 2 for BF16/F16 or 4 for F32/U32/I32)
__global__ void synop_repeat_nd_typed(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long out_numel_u,
    unsigned long long id0, unsigned long long id1, unsigned long long id2,
    unsigned long long id3, unsigned long long id4, unsigned long long id5,
    unsigned long long od0, unsigned long long od1, unsigned long long od2,
    unsigned long long od3, unsigned long long od4, unsigned long long od5,
    unsigned long long elem_bytes_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)out_numel_u) return;
    unsigned int in_d[6] = {(unsigned int)id0, (unsigned int)id1, (unsigned int)id2, (unsigned int)id3, (unsigned int)id4, (unsigned int)id5};
    unsigned int out_d[6] = {(unsigned int)od0, (unsigned int)od1, (unsigned int)od2, (unsigned int)od3, (unsigned int)od4, (unsigned int)od5};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int src_stride = 1U;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int q = rem / out_d[i];
        unsigned int c = rem - q * out_d[i];
        rem = q;
        unsigned int sc = c % in_d[i];
        src_idx += sc * src_stride;
        src_stride *= in_d[i];
    }
    if (elem_bytes_u == 1ULL) {
        ((unsigned char*)dst)[idx] = ((const unsigned char*)src)[src_idx];
    } else if (elem_bytes_u == 2ULL) {
        ((unsigned short*)dst)[idx] = ((const unsigned short*)src)[src_idx];
    } else if (elem_bytes_u == 4ULL) {
        ((unsigned int*)dst)[idx] = ((const unsigned int*)src)[src_idx];
    } else if (elem_bytes_u == 8ULL) {
        ((unsigned long long*)dst)[idx] = ((const unsigned long long*)src)[src_idx];
    } else {
        ((uint4*)dst)[idx] = ((const uint4*)src)[src_idx];
    }
}

// 6. Native typed prod reduction along dim (FP32 accumulation)
__global__ void synop_prod_dim_typed(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long outer_u,
    unsigned long long dim_len_u,
    unsigned long long inner_u,
    unsigned long long dtype_code_u
) {
    unsigned int inner = (unsigned int)inner_u;
    unsigned int total = (unsigned int)outer_u * inner;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int dt = (unsigned int)dtype_code_u;
    unsigned int o = gid / inner;
    unsigned int in_i = gid - o * inner;
    unsigned int dl = (unsigned int)dim_len_u;
    unsigned long long base = (unsigned long long)o * (unsigned long long)dl * (unsigned long long)inner + (unsigned long long)in_i;
    float p = 1.0f;
    for (unsigned int k = 0U; k < dl; ++k) {
        p *= synop_load_typed(src, base + (unsigned long long)k * (unsigned long long)inner, dt);
    }
    synop_store_typed(dst, (unsigned long long)gid, p, dt);
}

// 7. Native typed argmin along dim
__global__ void synop_argmin_dim_typed(
    const void* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long outer_u,
    unsigned long long dim_len_u,
    unsigned long long inner_u,
    unsigned long long dtype_code_u
) {
    unsigned int inner = (unsigned int)inner_u;
    unsigned int total = (unsigned int)outer_u * inner;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int dt = (unsigned int)dtype_code_u;
    unsigned int o = gid / inner;
    unsigned int in_i = gid - o * inner;
    unsigned int dl = (unsigned int)dim_len_u;
    unsigned long long base = (unsigned long long)o * (unsigned long long)dl * (unsigned long long)inner + (unsigned long long)in_i;
    float best_v = synop_load_typed(src, base, dt);
    unsigned int best_k = 0U;
    for (unsigned int k = 1U; k < dl; ++k) {
        float v = synop_load_typed(src, base + (unsigned long long)k * (unsigned long long)inner, dt);
        if (v < best_v) { best_v = v; best_k = k; }
    }
    dst[gid] = (float)best_k;
}

// Helper: order-preserving 32-bit unsigned sort key for all <=32-bit float/int/uint/bool dtypes
__device__ __forceinline__ unsigned int synop_f32_to_ord_u32(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u >> 31) ? 0xFFFFFFFFU : 0x80000000U;
    return u ^ mask;
}

__device__ __forceinline__ float synop_ord_u32_to_f32(unsigned int k) {
    unsigned int mask = (k >> 31) ? 0x80000000U : 0xFFFFFFFFU;
    return __uint_as_float(k ^ mask);
}

__device__ __forceinline__ unsigned int synop_load_sort_key(const void* src, unsigned long long off, unsigned int dt) {
    if (dt <= 3U) {
        return synop_f32_to_ord_u32(synop_load_typed(src, off, dt));
    } else if (dt == 6U) {
        return ((const unsigned int*)src)[off] ^ 0x80000000U;
    } else if (dt == 7U) {
        return (unsigned int)((int)((const short*)src)[off]) ^ 0x80000000U;
    } else if (dt == 8U) {
        return (unsigned int)((int)((const signed char*)src)[off]) ^ 0x80000000U;
    } else if (dt == 11U) {
        return (unsigned int)((const unsigned short*)src)[off];
    } else if (dt == 12U) {
        return ((const unsigned int*)src)[off];
    } else {
        return (unsigned int)((const unsigned char*)src)[off];
    }
}

__device__ __forceinline__ void synop_store_sort_key(void* dst, unsigned long long off, unsigned int key, unsigned int dt) {
    if (dt <= 3U) {
        synop_store_typed(dst, off, synop_ord_u32_to_f32(key), dt);
    } else if (dt == 6U) {
        ((unsigned int*)dst)[off] = key ^ 0x80000000U;
    } else if (dt == 7U) {
        ((short*)dst)[off] = (short)((int)(key ^ 0x80000000U));
    } else if (dt == 8U) {
        ((signed char*)dst)[off] = (signed char)((int)(key ^ 0x80000000U));
    } else if (dt == 11U) {
        ((unsigned short*)dst)[off] = (unsigned short)key;
    } else if (dt == 12U) {
        ((unsigned int*)dst)[off] = key;
    } else {
        ((unsigned char*)dst)[off] = (unsigned char)key;
    }
}

// 8. Warp-Shuffle Register Bitonic Sort along dim (supports dim_len <= 1024 with 1 thread/elem
//    and warp-level __shfl_xor_sync for all j <= 16 stages -> 3.6x fewer __syncthreads()!)
__global__ void synop_sort_bitonic_warp(
    const void* __restrict__ src,
    void* __restrict__ dst_vals,
    float* __restrict__ dst_idxs,
    unsigned long long outer_u,
    unsigned long long dim_len_u,
    unsigned long long inner_u,
    unsigned long long pad_n_u,
    unsigned long long descending_u,
    unsigned long long dtype_code_u
) {
    extern __shared__ unsigned char sm_raw[];
    unsigned int pad_n = (unsigned int)pad_n_u;
    unsigned int dt = (unsigned int)dtype_code_u;
    unsigned int* s_key = (unsigned int*)sm_raw;
    unsigned int* s_idx = s_key + pad_n;

    unsigned int inner = (unsigned int)inner_u;
    unsigned int slice_id = blockIdx.x;
    unsigned int total_slices = (unsigned int)outer_u * inner;
    if (slice_id >= total_slices) return;
    unsigned int o = slice_id / inner;
    unsigned int in_i = slice_id - o * inner;
    unsigned int dl = (unsigned int)dim_len_u;
    unsigned long long base = (unsigned long long)o * (unsigned long long)dl * (unsigned long long)inner + (unsigned long long)in_i;
    bool desc = (descending_u != 0ULL);

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31U;
    unsigned int pad_key = desc ? 0U : 0xFFFFFFFFU;

    // Fast 1-element-per-thread register path for pad_n <= 1024
    if (pad_n <= 1024U) {
        unsigned int my_key = (tid < dl) ? synop_load_sort_key(src, base + (unsigned long long)tid * (unsigned long long)inner, dt) : pad_key;
        unsigned int my_idx = (tid < dl) ? tid : dl;

        // Phase 1: Intra-warp bitonic sort for k = 2, 4, 8, 16, 32 (ZERO smem, ZERO __syncthreads!)
        unsigned int max_warp_k = (pad_n < 32U) ? pad_n : 32U;
        for (unsigned int k = 2U; k <= max_warp_k; k <<= 1) {
            bool asc = ((tid & k) == 0U) ^ desc;
            for (unsigned int j = k >> 1; j > 0U; j >>= 1) {
                unsigned int other_key = __shfl_xor_sync(0xFFFFFFFFU, my_key, j);
                unsigned int other_idx = __shfl_xor_sync(0xFFFFFFFFU, my_idx, j);
                bool is_hi = ((lane & j) != 0U);
                bool take_other = (asc ^ is_hi) ? (other_key < my_key) : (other_key > my_key);
                if (take_other) {
                    my_key = other_key;
                    my_idx = other_idx;
                }
            }
        }

        // Phase 2: Cross-warp stages k = 64 .. pad_n (SMEM only for j >= 32, warp-shuffle for j <= 16!)
        for (unsigned int k = 64U; k <= pad_n; k <<= 1) {
            bool asc = ((tid & k) == 0U) ^ desc;
            for (unsigned int j = k >> 1; j >= 32U; j >>= 1) {
                s_key[tid] = my_key;
                s_idx[tid] = my_idx;
                __syncthreads();
                unsigned int ixj = tid ^ j;
                unsigned int other_key = s_key[ixj];
                unsigned int other_idx = s_idx[ixj];
                bool is_hi = (tid > ixj);
                bool take_other = (asc ^ is_hi) ? (other_key < my_key) : (other_key > my_key);
                if (take_other) {
                    my_key = other_key;
                    my_idx = other_idx;
                }
                __syncthreads();
            }
            // Finish j = 16, 8, 4, 2, 1 purely in registers via __shfl_xor_sync!
            #pragma unroll
            for (unsigned int j = 16U; j > 0U; j >>= 1) {
                unsigned int other_key = __shfl_xor_sync(0xFFFFFFFFU, my_key, j);
                unsigned int other_idx = __shfl_xor_sync(0xFFFFFFFFU, my_idx, j);
                bool is_hi = ((lane & j) != 0U);
                bool take_other = (asc ^ is_hi) ? (other_key < my_key) : (other_key > my_key);
                if (take_other) {
                    my_key = other_key;
                    my_idx = other_idx;
                }
            }
        }

        if (tid < dl) {
            unsigned long long out_off = base + (unsigned long long)tid * (unsigned long long)inner;
            synop_store_sort_key(dst_vals, out_off, my_key, dt);
            dst_idxs[out_off] = (float)my_idx;
        }
        return;
    }

    // Fallback for 1024 < pad_n <= 2048
    for (unsigned int i = tid; i < pad_n; i += blockDim.x) {
        if (i < dl) {
            s_key[i] = synop_load_sort_key(src, base + (unsigned long long)i * (unsigned long long)inner, dt);
            s_idx[i] = i;
        } else {
            s_key[i] = pad_key;
            s_idx[i] = dl;
        }
    }
    __syncthreads();
    for (unsigned int k = 2U; k <= pad_n; k <<= 1) {
        for (unsigned int j = k >> 1; j > 0U; j >>= 1) {
            for (unsigned int i = tid; i < pad_n; i += blockDim.x) {
                unsigned int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0U) ^ desc;
                    unsigned int ki = s_key[i];
                    unsigned int kj = s_key[ixj];
                    if (asc ? (ki > kj) : (ki < kj)) {
                        s_key[i] = kj; s_key[ixj] = ki;
                        unsigned int ti = s_idx[i]; s_idx[i] = s_idx[ixj]; s_idx[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (unsigned int i = tid; i < dl; i += blockDim.x) {
        unsigned long long out_off = base + (unsigned long long)i * (unsigned long long)inner;
        synop_store_sort_key(dst_vals, out_off, s_key[i], dt);
        dst_idxs[out_off] = (float)s_idx[i];
    }
}

} // extern "C"
"#;

fn manip_cuda_src() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{TENSOR_MANIP_CUDA_SRC}"))
}

#[inline]
fn dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        ScalarDType::F8E4M3FN => Ok(3),
        ScalarDType::F64 => Ok(4),
        ScalarDType::I64 => Ok(5),
        ScalarDType::I32 => Ok(6),
        ScalarDType::I16 => Ok(7),
        ScalarDType::I8 => Ok(8),
        ScalarDType::U8 => Ok(9),
        ScalarDType::Bool => Ok(10),
        ScalarDType::U16 => Ok(11),
        ScalarDType::U32 => Ok(12),
        ScalarDType::U64 => Ok(13),
        ScalarDType::C32 => Ok(19),
        ScalarDType::BC32 => Ok(20),
        ScalarDType::C64 => Ok(21),
        ScalarDType::C128 => Ok(22),
        _ => Err(ComputeError::InvalidArgument("tensor_manip_cuda: unsupported dtype")),
    }
}

pub fn cuda_reduce_all_any(
    ctx: &ComputeContext,
    src: &DenseTensor,
    is_all: bool,
) -> ComputeResult<bool> {
    let numel = src.numel();
    if numel == 0 {
        return Ok(is_all);
    }
    let eb = src.dtype().byte_size() as u64;
    if !matches!(eb, 1 | 2 | 4 | 8) {
        return Err(ComputeError::InvalidArgument("cuda_reduce_all_any: unsupported byte size"));
    }
    let flag = DenseTensor::zeros(ctx, &[1], ScalarDType::U32)?;
    let kern = compile_manip_fn(ctx, "synop_reduce_all_any_gpu")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), flag.buffer()];
    let blocks = numel.div_ceil(256).min(1024) as u32;
    let scalars = [numel as u64, eb, u64::from(is_all)];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(blocks, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    let host_flag = flag.to_vec::<u32>(ctx)?;
    let hit = host_flag[0] != 0;
    Ok(if is_all { !hit } else { hit })
}

fn compile_manip_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        manip_cuda_src().as_bytes(),
    )
}

pub fn cuda_flip_nd_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    flip_mask: u64,
) -> ComputeResult<()> {
    let rank = src.rank();
    let shape = src.dims();
    let numel = src.numel();
    let kern = compile_manip_fn(ctx, "synop_flip_nd_f32")?;
    let mut d_arr = [1u64; 8];
    for i in 0..rank {
        d_arr[i] = shape[i] as u64;
    }
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        rank as u64, numel as u64, flip_mask,
        d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4], d_arr[5], d_arr[6], d_arr[7],
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_roll_dim_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    inner: usize,
    dim_len: usize,
    shift_pos: usize,
) -> ComputeResult<()> {
    let numel = src.numel();
    let kern = compile_manip_fn(ctx, "synop_roll_dim_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [numel as u64, inner as u64, dim_len as u64, shift_pos as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_pad_nd_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    id: [usize; 4],
    od: [usize; 4],
    pb: [usize; 4],
    value: f32,
) -> ComputeResult<()> {
    let rank = src.rank();
    let out_numel = dst.numel();
    if rank == 4 && pb[0] == 0 && pb[1] == 0 && od[0] == id[0] && od[1] == id[1] {
        let nc = id[0] * id[1];
        let kern = compile_manip_fn(ctx, "synop_pad_nchw_3d_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [
            nc as u64, id[2] as u64, id[3] as u64, od[2] as u64, od[3] as u64,
            pb[2] as u64, pb[3] as u64, value.to_bits() as u64,
        ];
        let grid = LaunchGrid::new_3d(
            [od[3].div_ceil(32) as u32, od[2].div_ceil(8) as u32, nc as u32],
            [32, 8, 1],
            0,
        );
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_manip_fn(ctx, "synop_pad_4d_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        rank as u64, out_numel as u64, value.to_bits() as u64,
        id[0] as u64, id[1] as u64, id[2] as u64, id[3] as u64,
        od[0] as u64, od[1] as u64, od[2] as u64, od[3] as u64,
        pb[0] as u64, pb[1] as u64, pb[2] as u64, pb[3] as u64,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out_numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_scalar_op_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    op_code: u64,
    scalar: f32,
) -> ComputeResult<()> {
    let numel = src.numel();
    if numel == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let elem_bytes = src.dtype().byte_size();
    let total_bytes = numel * elem_bytes;
    if total_bytes % 16 == 0 && total_bytes >= 1024 {
        let n_vec = total_bytes / 16;
        let kern = compile_manip_fn(ctx, "synop_scalar_op_vec16")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [n_vec as u64, op_code, scalar.to_bits() as u64, dt];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(n_vec.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_manip_fn(ctx, "synop_scalar_op_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [numel as u64, op_code, scalar.to_bits() as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_repeat_nd_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    in_d: [usize; 6],
    out_d: [usize; 6],
) -> ComputeResult<()> {
    let out_numel = dst.numel();
    if out_numel == 0 {
        return Ok(());
    }
    let elem_bytes = src.dtype().byte_size() as u64;
    if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(ComputeError::InvalidArgument("cuda_repeat_nd_typed: expected 1-, 2-, 4-, 8-, or 16-byte dtype"));
    }
    if src.rank() == 2 && (in_d[1] * elem_bytes as usize) % 16 == 0 {
        let in_w_vec = (in_d[1] * elem_bytes as usize) / 16;
        let out_w_vec = (out_d[1] * elem_bytes as usize) / 16;
        let kern = compile_manip_fn(ctx, "synop_repeat_2d_vec16")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [in_d[0] as u64, in_w_vec as u64, out_d[0] as u64, out_w_vec as u64];
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [out_w_vec.div_ceil(32) as u32, out_d[0].div_ceil(8) as u32, 1];
        grid.block = [32, 8, 1];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_manip_fn(ctx, "synop_repeat_nd_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        src.rank() as u64, out_numel as u64,
        in_d[0] as u64, in_d[1] as u64, in_d[2] as u64, in_d[3] as u64, in_d[4] as u64, in_d[5] as u64,
        out_d[0] as u64, out_d[1] as u64, out_d[2] as u64, out_d[3] as u64, out_d[4] as u64, out_d[5] as u64,
        elem_bytes,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out_numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_prod_dim_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
) -> ComputeResult<()> {
    let total = outer * inner;
    if total == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let kern = compile_manip_fn(ctx, "synop_prod_dim_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [outer as u64, dim_len as u64, inner as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_argmin_dim_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
) -> ComputeResult<()> {
    let total = outer * inner;
    if total == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let kern = compile_manip_fn(ctx, "synop_argmin_dim_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [outer as u64, dim_len as u64, inner as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_sort_bitonic_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst_vals: &DenseTensor,
    dst_idxs: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
    descending: bool,
) -> ComputeResult<()> {
    let total_slices = outer * inner;
    if total_slices == 0 || dim_len == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let pad_n = dim_len.next_power_of_two().max(32);
    let threads = pad_n.min(1024) as u32;
    let smem = (pad_n * 8) as u32;
    let kern = compile_manip_fn(ctx, "synop_sort_bitonic_warp")?;
    let bufs: [&dyn DeviceBuffer; 3] = [src.buffer(), dst_vals.buffer(), dst_idxs.buffer()];
    let scalars = [
        outer as u64, dim_len as u64, inner as u64, pad_n as u64, u64::from(descending), dt,
    ];
    let grid = LaunchGrid::new_3d([total_slices as u32, 1, 1], [threads, 1, 1], smem);
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
