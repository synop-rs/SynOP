//! Fused GPU Quantized GEMV Kernels (`y[M] = W_q[M, K] * x[K]`) compiled via NVRTC on-device.
//!
//! Covers all major LLM weight-only & microscaling decode kernels with 1-warp-per-row
//! `__shfl_down_sync` reduction (zero shared memory bank conflicts):
//! - `gemv_q4_0_f32` (GGUF Q4_0, 18B/32e)
//! - `gemv_q4_k_f32` (GGUF Q4_K, 144B/256e, exact 6-bit packed scales)
//! - `gemv_mxfp4_f32` (OCP MXFP4 E2M1 + E8M0, 16B+1B/32e)
//! - `gemv_bitnet158_f32` (BitNet 1.58 I2_S, 32B/128e, add-only inner loop)

use crate::core::{
    CompiledKernel, DeviceBuffer, DeviceKind, ExecutionContext, ExecutionStream, HalResult,
    HardwareDevice, KernelArgs, KernelSpec, LaunchGrid,
};

const QUANT_GEMV_CUDA_SRC: &str = r#"
__device__ __constant__ float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

__device__ __forceinline__ float decode_f16_le(unsigned char lo, unsigned char hi) {
    unsigned int bits = (unsigned int)lo | ((unsigned int)hi << 8);
    unsigned int sign32 = (bits & 0x8000u) << 16;
    unsigned int exp16 = (bits >> 10) & 0x1Fu;
    unsigned int mant16 = bits & 0x03FFu;
    if (exp16 != 0u && exp16 != 31u) {
        return __int_as_float(sign32 | ((exp16 + 112u) << 23) | (mant16 << 13));
    }
    if (exp16 == 0u) {
        if (mant16 == 0u) return __int_as_float(sign32);
        unsigned int lz = __clz(mant16) - 21u;
        return __int_as_float(sign32 | ((113u - lz) << 23) | ((mant16 << (lz + 13u)) & 0x007FFFFFu));
    }
    if (mant16 == 0u) return __int_as_float(sign32 | 0x7F800000u);
    return __int_as_float(0x7FC00000u);
}

__device__ __forceinline__ float decode_e8m0_pow2(unsigned char e) {
    if (e == 0x00) return __int_as_float(0x00400000);
    if (e == 0xFF) return __int_as_float(0x7FC00000);
    return __int_as_float(((unsigned int)e) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// 4 warps (128 threads) per block -> 4 output rows per block; each warp reduces one row across K.
extern "C" __global__ void gemv_q4_0_f32(
    const unsigned char* __restrict__ w_q4,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long blocks_per_row
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + warp_id;
    if (row >= m) return;

    const unsigned char* row_ptr = w_q4 + row * blocks_per_row * 18ULL;
    float acc = 0.0f;
    for (unsigned long long b = lane; b < blocks_per_row; b += 32ULL) {
        const unsigned char* bp = row_ptr + b * 18ULL;
        float d = decode_f16_le(bp[0], bp[1]);
        const float* xp = x + b * 32ULL;
        float local = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned char byte = bp[2 + j];
            float q0 = (float)((int)(byte & 0x0Fu) - 8);
            float q1 = (float)((int)((byte >> 4) & 0x0Fu) - 8);
            local = fmaf(q0, xp[j], local);
            local = fmaf(q1, xp[j + 16], local);
        }
        acc = fmaf(d, local, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) y[row] = acc;
}

extern "C" __global__ void gemv_q4_k_f32(
    const unsigned char* __restrict__ w_q4k,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long blocks_per_row
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + warp_id;
    if (row >= m) return;

    const unsigned char* row_ptr = w_q4k + row * blocks_per_row * 144ULL;
    float acc = 0.0f;
    // Each lane in the warp handles 1 of the 32 elements inside each 64-element pair (2 nibbles -> 2 elements)!
    for (unsigned long long b = 0; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 144ULL;
        float d = decode_f16_le(bp[0], bp[1]);
        float dmin = decode_f16_le(bp[2], bp[3]);
        const unsigned char* sc_p = bp + 4;
        const unsigned char* qs = bp + 16;
        const float* xp = x + b * 256ULL;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j0 = g * 2;
            int j1 = g * 2 + 1;
            unsigned char sc0, m0, sc1, m1;
            if (j0 < 4) {
                sc0 = sc_p[j0] & 63u;
                m0  = sc_p[j0 + 4] & 63u;
                sc1 = sc_p[j1] & 63u;
                m1  = sc_p[j1 + 4] & 63u;
            } else {
                sc0 = (sc_p[j0 + 4] & 0x0Fu) | ((sc_p[j0 - 4] >> 6) << 4);
                m0  = (sc_p[j0 + 4] >> 4)    | ((sc_p[j0] >> 6) << 4);
                sc1 = (sc_p[j1 + 4] & 0x0Fu) | ((sc_p[j1 - 4] >> 6) << 4);
                m1  = (sc_p[j1 + 4] >> 4)    | ((sc_p[j1] >> 6) << 4);
            }
            unsigned char q = qs[g * 32 + lane];
            float v0 = fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)m0));
            float v1 = fmaf(d * (float)sc1, (float)(q >> 4),    -(dmin * (float)m1));
            acc = fmaf(v0, xp[g * 64 + lane], acc);
            acc = fmaf(v1, xp[g * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) y[row] = acc;
}

extern "C" __global__ void gemv_mxfp4_f32(
    const unsigned char* __restrict__ w_data,
    const unsigned char* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long blocks_per_row
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + warp_id;
    if (row >= m) return;

    const unsigned char* d_row = w_data + row * blocks_per_row * 16ULL;
    const unsigned char* s_row = w_scales + row * blocks_per_row;
    float acc = 0.0f;
    for (unsigned long long b = lane; b < blocks_per_row; b += 32ULL) {
        unsigned char s_raw = s_row[b];
        float sf = decode_e8m0_pow2(s_raw);
        const unsigned char* dp = d_row + b * 16ULL;
        const float* xp = x + b * 32ULL;
        float local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            unsigned char byte = dp[i];
            local = fmaf(FP4_E2M1_LUT[byte & 0x0Fu], xp[i * 2], local);
            local = fmaf(FP4_E2M1_LUT[byte >> 4],    xp[i * 2 + 1], local);
        }
        acc = fmaf(sf, local, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) y[row] = acc;
}

extern "C" __global__ void gemv_bitnet158_f32(
    const unsigned char* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long m,
    unsigned long long blocks_per_row
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + warp_id;
    if (row >= m) return;

    const unsigned char* p_row = w_packed + row * blocks_per_row * 32ULL;
    const float* s_row = w_scales + row * blocks_per_row;
    float acc = 0.0f;
    // Each lane handles byte `lane` (4 trits at positions lane, lane+32, lane+64, lane+96) -> coalesced!
    for (unsigned long long b = 0; b < blocks_per_row; ++b) {
        unsigned char byte = p_row[b * 32ULL + lane];
        const float* xp = x + b * 128ULL;
        float local = 0.0f;
        unsigned char c0 = byte & 0x03u;
        unsigned char c1 = (byte >> 2) & 0x03u;
        unsigned char c2 = (byte >> 4) & 0x03u;
        unsigned char c3 = (byte >> 6) & 0x03u;
        local += (c0 == 2u ? xp[lane] : (c0 == 0u ? -xp[lane] : 0.0f));
        local += (c1 == 2u ? xp[lane + 32] : (c1 == 0u ? -xp[lane + 32] : 0.0f));
        local += (c2 == 2u ? xp[lane + 64] : (c2 == 0u ? -xp[lane + 64] : 0.0f));
        local += (c3 == 2u ? xp[lane + 96] : (c3 == 0u ? -xp[lane + 96] : 0.0f));
        acc = fmaf(s_row[b], local, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) y[row] = acc;
}
"#;

/// Compiled set of fused GPU quantized GEMV kernels (`Q4_0`, `Q4_K`, `MXFP4`, `BitNet158`).
pub struct CudaQuantGemvEngine {
    k_q4_0: Box<dyn CompiledKernel>,
    k_q4_k: Box<dyn CompiledKernel>,
    k_mxfp4: Box<dyn CompiledKernel>,
    k_bitnet158: Box<dyn CompiledKernel>,
}

impl CudaQuantGemvEngine {
    pub fn compile(dev: &dyn HardwareDevice) -> HalResult<Self> {
        let make = |entry: &str| {
            dev.compile_kernel(&KernelSpec::new(
                entry,
                entry,
                DeviceKind::CUDA,
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                QUANT_GEMV_CUDA_SRC.as_bytes(),
            ))
        };
        Ok(Self {
            k_q4_0: make("gemv_q4_0_f32")?,
            k_q4_k: make("gemv_q4_k_f32")?,
            k_mxfp4: make("gemv_mxfp4_f32")?,
            k_bitnet158: make("gemv_bitnet158_f32")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_0(
        &self,
        dev: &dyn HardwareDevice,
        stream: &dyn ExecutionStream,
        w_q4: &dyn DeviceBuffer,
        x: &dyn DeviceBuffer,
        y: &dyn DeviceBuffer,
        m: usize,
        k: usize,
    ) -> HalResult<()> {
        let grid = LaunchGrid::new_1d((m as u32).div_ceil(4), 128);
        let bufs: [&dyn DeviceBuffer; 3] = [w_q4, x, y];
        let scalars = [m as u64, (k / 32) as u64];
        dev.launch(
            stream,
            self.k_q4_0.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ExecutionContext::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_q4_k(
        &self,
        dev: &dyn HardwareDevice,
        stream: &dyn ExecutionStream,
        w_q4k: &dyn DeviceBuffer,
        x: &dyn DeviceBuffer,
        y: &dyn DeviceBuffer,
        m: usize,
        k: usize,
    ) -> HalResult<()> {
        let grid = LaunchGrid::new_1d((m as u32).div_ceil(4), 128);
        let bufs: [&dyn DeviceBuffer; 3] = [w_q4k, x, y];
        let scalars = [m as u64, (k / 256) as u64];
        dev.launch(
            stream,
            self.k_q4_k.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ExecutionContext::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp4(
        &self,
        dev: &dyn HardwareDevice,
        stream: &dyn ExecutionStream,
        w_data: &dyn DeviceBuffer,
        w_scales: &dyn DeviceBuffer,
        x: &dyn DeviceBuffer,
        y: &dyn DeviceBuffer,
        m: usize,
        k: usize,
    ) -> HalResult<()> {
        let grid = LaunchGrid::new_1d((m as u32).div_ceil(4), 128);
        let bufs: [&dyn DeviceBuffer; 4] = [w_data, w_scales, x, y];
        let scalars = [m as u64, (k / 32) as u64];
        dev.launch(
            stream,
            self.k_mxfp4.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ExecutionContext::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_bitnet158(
        &self,
        dev: &dyn HardwareDevice,
        stream: &dyn ExecutionStream,
        w_packed: &dyn DeviceBuffer,
        w_scales: &dyn DeviceBuffer,
        x: &dyn DeviceBuffer,
        y: &dyn DeviceBuffer,
        m: usize,
        k: usize,
    ) -> HalResult<()> {
        let grid = LaunchGrid::new_1d((m as u32).div_ceil(4), 128);
        let bufs: [&dyn DeviceBuffer; 4] = [w_packed, w_scales, x, y];
        let scalars = [m as u64, (k / 128) as u64];
        dev.launch(
            stream,
            self.k_bitnet158.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ExecutionContext::default(),
        )
    }
}
