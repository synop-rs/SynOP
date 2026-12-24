// Shared CUDA device/PTX helpers for all SynOP NVRTC kernels:
// warp reductions, BF16/F16/FP8-E4M3FN/NVFP4 conversions, and Ampere/Ada/Blackwell PTX wrappers.

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xffffffff, val, 16);
    val += __shfl_down_sync(0xffffffff, val, 8);
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 16));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 8));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 4));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 2));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 1));
    return val;
}

__device__ __forceinline__ float synop_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short synop_f32_to_bf16_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) return (unsigned short)((bits >> 16) | 0x0040U);
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return (unsigned short)(bits >> 16);
}

// IEEE-754 binary16 (F16) <-> F32 conversion:
// 1-cycle hardware PTX `cvt.f32.f16`/`cvt.rn.f16.f32` on CUDA SM 5.3+, portable bit-ops fallback for HIP/older.
__device__ __forceinline__ float synop_f16_to_f32(unsigned short h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#else
    unsigned int sign = ((unsigned int)(h & 0x8000U)) << 16;
    unsigned int exp = (h >> 10) & 0x1FU;
    unsigned int mant = h & 0x03FFU;
    unsigned int out;
    if (exp == 0U) {
        if (mant == 0U) {
            out = sign;
        } else {
            unsigned int e = 127U - 14U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1;
                e -= 1U;
            }
            mant &= 0x03FFU;
            out = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31U) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
#endif
}

__device__ __forceinline__ unsigned short synop_f32_to_f16_rn(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int sign = (bits >> 16) & 0x8000U;
    unsigned int abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x47800000U) {
        if (abs_bits > 0x7F800000U) return (unsigned short)(sign | 0x7E00U);
        return (unsigned short)(sign | 0x7C00U);
    }
    if (abs_bits < 0x38800000U) {
        if (abs_bits < 0x33000000U) return (unsigned short)sign;
        unsigned int exp = (abs_bits >> 23);
        unsigned int mant = (abs_bits & 0x007FFFFFU) | 0x00800000U;
        unsigned int shift = 126U - exp;
        unsigned int half_mant = mant >> shift;
        unsigned int round_bit = (mant >> (shift - 1U)) & 1U;
        half_mant += round_bit;
        return (unsigned short)(sign | half_mant);
    }
    unsigned int exp = ((abs_bits >> 23) - 112U) << 10;
    unsigned int mant = (abs_bits >> 13) & 0x03FFU;
    unsigned int round_bits = abs_bits & 0x1FFFU;
    unsigned int res = exp | mant;
    if (round_bits > 0x1000U || (round_bits == 0x1000U && (res & 1U))) {
        res += 1U;
    }
    return (unsigned short)(sign | res);
#endif
}

// FP8 E4M3FN <-> F32 (IEEE/OCP E4M3FN: 1 sign, 4 exp bias=7, 3 mant, max=448.0, NaN=0x7F/0xFF)
__device__ __forceinline__ float synop_fp8_e4m3_to_f32(unsigned char v) {
    unsigned int sign = ((unsigned int)(v & 0x80U)) << 24;
    unsigned int exp = (v >> 3) & 0x0FU;
    unsigned int mant = v & 0x07U;
    if (exp == 0U) {
        if (mant == 0U) return __uint_as_float(sign);
        float f = (float)mant * (1.0f / 512.0f);
        return sign ? -f : f;
    }
    if (exp == 15U && mant == 7U) return __uint_as_float(sign | 0x7FC00000U);
    unsigned int f32_bits = sign | ((exp + 120U) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ unsigned char synop_f32_to_fp8_e4m3_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80U);
    float ax = fabsf(x);
    if (ax != ax) return (unsigned char)(sign | 0x7FU);
    if (ax >= 448.0f) return (unsigned char)(sign | 0x7EU);
    if (ax < (1.0f / 512.0f)) {
        unsigned int q = (unsigned int)rintf(ax * 512.0f);
        return (unsigned char)(sign | (q & 0x07U));
    }
    unsigned int abs_bits = __float_as_uint(ax);
    int exp = (int)((abs_bits >> 23) & 0xFFU) - 120;
    if (exp <= 0) {
        unsigned int q = (unsigned int)rintf(ax * 512.0f);
        if (q >= 8U) return (unsigned char)(sign | (1U << 3));
        return (unsigned char)(sign | (q & 0x07U));
    }
    unsigned int mant = (abs_bits >> 20) & 0x07U;
    unsigned int rem = abs_bits & 0xFFFFFU;
    unsigned int code = ((unsigned int)exp << 3) | mant;
    if (rem > 0x80000U || (rem == 0x80000U && (code & 1U))) code += 1U;
    if (code > 0x7EU) code = 0x7EU;
    return (unsigned char)(sign | code);
}

// NVFP4 (OCP E2M1 4-bit signed float) LUT decode: nibble in [0..15] -> exact f32 value.
__device__ __forceinline__ float synop_nvfp4_e2m1_to_f32(unsigned int nib) {
    const float mag_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = mag_lut[nib & 7U];
    return (nib & 8U) ? -v : v;
}

// Unified native typed load/store (`dtype_code`: 0 = F32, 1 = BF16, 2 = F16, 3 = FP8_E4M3FN).
__device__ __forceinline__ float synop_load_typed(const void* ptr, unsigned long long idx, unsigned int dtype_code) {
    if (dtype_code == 0U) {
        return ((const float*)ptr)[idx];
    } else if (dtype_code == 1U) {
        return synop_bf16_to_f32(((const unsigned short*)ptr)[idx]);
    } else if (dtype_code == 2U) {
        return synop_f16_to_f32(((const unsigned short*)ptr)[idx]);
    } else {
        return synop_fp8_e4m3_to_f32(((const unsigned char*)ptr)[idx]);
    }
}

__device__ __forceinline__ void synop_store_typed(void* ptr, unsigned long long idx, float val, unsigned int dtype_code) {
    if (dtype_code == 0U) {
        ((float*)ptr)[idx] = val;
    } else if (dtype_code == 1U) {
        ((unsigned short*)ptr)[idx] = synop_f32_to_bf16_rn(val);
    } else if (dtype_code == 2U) {
        ((unsigned short*)ptr)[idx] = synop_f32_to_f16_rn(val);
    } else {
        ((unsigned char*)ptr)[idx] = synop_f32_to_fp8_e4m3_rn(val);
    }
}

__device__ __forceinline__ unsigned int synop_smem_u32(const void* ptr) {
    unsigned int addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void synop_cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if __CUDA_ARCH__ >= 800
    unsigned int dst = synop_smem_u32(smem_ptr);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    float4* d = (float4*)smem_ptr;
    *d = pred ? (*(const float4*)gmem_ptr) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void synop_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void synop_cp_async_wait_0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void synop_cp_async_wait_1() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void synop_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr
) {
#if __CUDA_ARCH__ >= 750
    unsigned int addr = synop_smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    r0 = r1 = r2 = r3 = 0U;
#endif
}

__device__ __forceinline__ void synop_mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}
