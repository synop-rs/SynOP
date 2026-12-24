//! Shared inline CUDA device/PTX helpers concatenated into NVRTC kernel sources
//! to avoid duplicating BF16 conversions, TF32 MMA, `ldmatrix`, and `cp.async` wrappers.

/// Common BF16 conversion + Ampere/Ada/Blackwell Tensor Core (`mma.sync`, `ldmatrix`, `cp.async`) helpers.
pub const CUDA_COMMON_PTX_HELPERS: &str = r#"
__device__ __forceinline__ float synop_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short synop_f32_to_bf16_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return (unsigned short)(bits >> 16);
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
"#;
