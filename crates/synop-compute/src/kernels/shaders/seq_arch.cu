// Next-Generation Sequence Architecture Fused CUDA Kernels:
//   1. `synop_delta_seq_fwd_fast`: Zero-barrier warp-resident register kernel (4 V-cols/warp, DK <= 128)
//      + `synop_delta_seq_fwd`: general fallback for 128 < DK <= 256.
//      Supports GLA (0), GatedDeltaNet (1), KDA (2), Complex-KDA (3), SolarDelta/FlashSDA (4), Muir (5).
//   2. `synop_mamba2_ssd_fwd`: Zero-barrier warp-resident Mamba-2 SSD (4 P-cols/warp, N <= 128)
//   3. `synop_mla_dense_fwd`: Single-token / short-Q fused absorbed MLA (0 HBM score scratch)
//   4. `synop_mla_add_scale_masked_softmax_to_bf16`: Epilogue for cuBLASLt Tensor Core MLA Prefill!
//
// Requires `common_ptx.cuh` to be prepended.

template <int DT>
__device__ __forceinline__ float synop_load_ct(const void* __restrict__ ptr, unsigned long long idx) {
    if (DT == 0) return ((const float*)ptr)[idx];
    if (DT == 1) return synop_bf16_to_f32(((const unsigned short*)ptr)[idx]);
    return synop_f16_to_f32(((const unsigned short*)ptr)[idx]);
}

template <int DT>
__device__ __forceinline__ void synop_store_ct(void* __restrict__ ptr, unsigned long long idx, float val) {
    if (DT == 0) ((float*)ptr)[idx] = val;
    else if (DT == 1) ((unsigned short*)ptr)[idx] = synop_f32_to_bf16_rn(val);
    else ((unsigned short*)ptr)[idx] = synop_f32_to_f16_rn(val);
}

// 1a. Zero-Barrier Warp-Resident Gated Delta Kernel (DK <= 128, 4 V-cols per warp -> ZERO __syncthreads!)
// Compile-time DT specialization eliminates all runtime dtype branches inside the t=0..T recurrence loop.
template <int DT>
__device__ __forceinline__ void synop_delta_seq_fwd_fast_impl(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ alpha,
    const void* __restrict__ beta_erase,
    const void* __restrict__ beta_write,
    const void* __restrict__ readout,
    const float* __restrict__ init_state,
    void* __restrict__ O,
    float* __restrict__ final_state,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long DK,
    unsigned long long DV,
    unsigned long long mode,
    unsigned long long group_size,
    unsigned long long has_init
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x; // 0..31
    unsigned long long dv0 = (unsigned long long)blockIdx.y * 4ULL;
    if (dv0 >= DV) return;

    unsigned int dk = (unsigned int)DK;
    unsigned int grp = (unsigned int)group_size;
    unsigned int n_grp = (mode == 4ULL) ? (unsigned int)((DK + group_size - 1ULL) / group_size) : dk;

    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        s0[e] = 0.0f; s1[e] = 0.0f; s2[e] = 0.0f; s3[e] = 0.0f;
    }

    unsigned long long state_base = bh * DK * DV;
    bool v1_ok = (dv0 + 1ULL) < DV;
    bool v2_ok = (dv0 + 2ULL) < DV;
    bool v3_ok = (dv0 + 3ULL) < DV;

    if (has_init) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                unsigned long long base = state_base + (unsigned long long)k_idx * DV + dv0;
                s0[e] = init_state[base];
                if (v1_ok) s1[e] = init_state[base + 1ULL];
                if (v2_ok) s2[e] = init_state[base + 2ULL];
                if (v3_ok) s3[e] = init_state[base + 3ULL];
            }
        }
    }

    unsigned long long qk_bh_off = bh * T * DK;
    unsigned long long vo_bh_off = bh * T * DV;
    unsigned long long sc_bh_off = bh * T;
    unsigned long long a_stride  = (mode == 1ULL) ? 1ULL : ((mode == 4ULL) ? (unsigned long long)n_grp : DK);
    unsigned long long a_bh_off  = bh * T * a_stride;

    for (unsigned long long t = 0ULL; t < T; ++t) {
        unsigned long long qk_off = qk_bh_off + t * DK;
        unsigned long long a_off  = a_bh_off + t * a_stride;
        unsigned long long vo_off = vo_bh_off + t * DV + dv0;

        float v0 = synop_load_ct<DT>(V, vo_off);
        float v1 = v1_ok ? synop_load_ct<DT>(V, vo_off + 1ULL) : 0.0f;
        float v2 = v2_ok ? synop_load_ct<DT>(V, vo_off + 2ULL) : 0.0f;
        float v3 = v3_ok ? synop_load_ct<DT>(V, vo_off + 3ULL) : 0.0f;

        float a_sc   = (mode == 1ULL) ? synop_load_ct<DT>(alpha, a_off) : 1.0f;
        float beta_e = (mode != 0ULL) ? synop_load_ct<DT>(beta_erase, sc_bh_off + t) : 0.0f;
        float beta_w = (mode == 5ULL) ? synop_load_ct<DT>(beta_write, sc_bh_off + t) : beta_e;

        float qv[4], kv[4];
        float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                float q_tmp = synop_load_ct<DT>(Q, qk_off + k_idx);
                if (mode == 5ULL) q_tmp *= synop_load_ct<DT>(readout, qk_off + k_idx);
                qv[e] = q_tmp;
                kv[e] = synop_load_ct<DT>(K, qk_off + k_idx);
                float g = (mode == 1ULL) ? a_sc
                        : (mode == 4ULL) ? synop_load_ct<DT>(alpha, a_off + (k_idx / grp))
                        : synop_load_ct<DT>(alpha, a_off + k_idx);
                s0[e] *= g; s1[e] *= g; s2[e] *= g; s3[e] *= g;
                if (mode != 0ULL) {
                    ks0 = fmaf(kv[e], s0[e], ks0);
                    ks1 = fmaf(kv[e], s1[e], ks1);
                    ks2 = fmaf(kv[e], s2[e], ks2);
                    ks3 = fmaf(kv[e], s3[e], ks3);
                }
            } else {
                qv[e] = 0.0f; kv[e] = 0.0f;
            }
        }

        float d0, d1, d2, d3;
        if (mode == 0ULL) {
            d0 = v0; d1 = v1; d2 = v2; d3 = v3;
        } else {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ks0 += __shfl_xor_sync(0xFFFFFFFFu, ks0, off);
                ks1 += __shfl_xor_sync(0xFFFFFFFFu, ks1, off);
                ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
                ks3 += __shfl_xor_sync(0xFFFFFFFFu, ks3, off);
            }
            if (mode == 5ULL) {
                d0 = beta_w * v0 - beta_e * ks0;
                d1 = beta_w * v1 - beta_e * ks1;
                d2 = beta_w * v2 - beta_e * ks2;
                d3 = beta_w * v3 - beta_e * ks3;
            } else {
                d0 = beta_e * (v0 - ks0);
                d1 = beta_e * (v1 - ks1);
                d2 = beta_e * (v2 - ks2);
                d3 = beta_e * (v3 - ks3);
            }
        }

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            s0[e] = fmaf(kv[e], d0, s0[e]);
            s1[e] = fmaf(kv[e], d1, s1[e]);
            s2[e] = fmaf(kv[e], d2, s2[e]);
            s3[e] = fmaf(kv[e], d3, s3[e]);
            o0 = fmaf(qv[e], s0[e], o0);
            o1 = fmaf(qv[e], s1[e], o1);
            o2 = fmaf(qv[e], s2[e], o2);
            o3 = fmaf(qv[e], s3[e], o3);
        }
        o0 = warp_reduce_sum(o0);
        o1 = warp_reduce_sum(o1);
        o2 = warp_reduce_sum(o2);
        o3 = warp_reduce_sum(o3);
        if (lane == 0u) {
            synop_store_ct<DT>(O, vo_off, o0);
            if (v1_ok) synop_store_ct<DT>(O, vo_off + 1ULL, o1);
            if (v2_ok) synop_store_ct<DT>(O, vo_off + 2ULL, o2);
            if (v3_ok) synop_store_ct<DT>(O, vo_off + 3ULL, o3);
        }
    }

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int k_idx = lane + (unsigned int)(e * 32);
        if (k_idx < dk) {
            unsigned long long base = state_base + (unsigned long long)k_idx * DV + dv0;
            final_state[base] = s0[e];
            if (v1_ok) final_state[base + 1ULL] = s1[e];
            if (v2_ok) final_state[base + 2ULL] = s2[e];
            if (v3_ok) final_state[base + 3ULL] = s3[e];
        }
    }
}

extern "C" {

__global__ void synop_delta_seq_fwd_fast_f32(
    const void* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
    const void* __restrict__ alpha, const void* __restrict__ beta_erase, const void* __restrict__ beta_write,
    const void* __restrict__ readout, const float* __restrict__ init_state,
    void* __restrict__ O, float* __restrict__ final_state,
    unsigned long long bh_total, unsigned long long T, unsigned long long DK, unsigned long long DV,
    unsigned long long mode, unsigned long long group_size, unsigned long long has_init, unsigned long long _dt
) {
    synop_delta_seq_fwd_fast_impl<0>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
}

__global__ void synop_delta_seq_fwd_fast_bf16(
    const void* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
    const void* __restrict__ alpha, const void* __restrict__ beta_erase, const void* __restrict__ beta_write,
    const void* __restrict__ readout, const float* __restrict__ init_state,
    void* __restrict__ O, float* __restrict__ final_state,
    unsigned long long bh_total, unsigned long long T, unsigned long long DK, unsigned long long DV,
    unsigned long long mode, unsigned long long group_size, unsigned long long has_init, unsigned long long _dt
) {
    synop_delta_seq_fwd_fast_impl<1>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
}

__global__ void synop_delta_seq_fwd_fast_f16(
    const void* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
    const void* __restrict__ alpha, const void* __restrict__ beta_erase, const void* __restrict__ beta_write,
    const void* __restrict__ readout, const float* __restrict__ init_state,
    void* __restrict__ O, float* __restrict__ final_state,
    unsigned long long bh_total, unsigned long long T, unsigned long long DK, unsigned long long DV,
    unsigned long long mode, unsigned long long group_size, unsigned long long has_init, unsigned long long _dt
) {
    synop_delta_seq_fwd_fast_impl<2>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
}

__global__ void synop_delta_seq_fwd_fast(
    const void* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
    const void* __restrict__ alpha, const void* __restrict__ beta_erase, const void* __restrict__ beta_write,
    const void* __restrict__ readout, const float* __restrict__ init_state,
    void* __restrict__ O, float* __restrict__ final_state,
    unsigned long long bh_total, unsigned long long T, unsigned long long DK, unsigned long long DV,
    unsigned long long mode, unsigned long long group_size, unsigned long long has_init, unsigned long long dt_u64
) {
    if (dt_u64 == 0ULL) synop_delta_seq_fwd_fast_impl<0>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
    else if (dt_u64 == 1ULL) synop_delta_seq_fwd_fast_impl<1>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
    else synop_delta_seq_fwd_fast_impl<2>(Q, K, V, alpha, beta_erase, beta_write, readout, init_state, O, final_state, bh_total, T, DK, DV, mode, group_size, has_init);
}

// 1b. General fallback for 128 < DK <= 256 (SMEM-shared 4 warps/CTA)
__global__ void synop_delta_seq_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ alpha,
    const void* __restrict__ beta_erase,
    const void* __restrict__ beta_write,
    const void* __restrict__ readout,
    const float* __restrict__ init_state,
    void* __restrict__ O,
    float* __restrict__ final_state,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long DK,
    unsigned long long DV,
    unsigned long long mode,
    unsigned long long group_size,
    unsigned long long has_init,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long dv_col = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int dk = (unsigned int)DK;
    unsigned int n_grp = (mode == 4ULL) ? (unsigned int)((DK + group_size - 1ULL) / group_size) : dk;

    __shared__ float sm_q[256];
    __shared__ float sm_k[256];
    __shared__ float sm_a[256];
    __shared__ float sm_r[256];
    __shared__ float sm_scalars[3];

    float s[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = 0.0f;

    unsigned long long state_base = bh * DK * DV;
    if (has_init && dv_col < DV) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) s[e] = init_state[state_base + (unsigned long long)k_idx * DV + dv_col];
        }
    }

    unsigned long long qk_bh_off = bh * T * DK;
    unsigned long long vo_bh_off = bh * T * DV;
    unsigned long long sc_bh_off = bh * T;
    unsigned long long a_stride  = (mode == 1ULL) ? 1ULL : ((mode == 4ULL) ? (unsigned long long)n_grp : DK);
    unsigned long long a_bh_off  = bh * T * a_stride;

    for (unsigned long long t = 0ULL; t < T; ++t) {
        unsigned long long qk_off = qk_bh_off + t * DK;
        unsigned long long a_off  = a_bh_off + t * a_stride;
        for (unsigned int idx = tid; idx < dk; idx += 128u) {
            sm_q[idx] = synop_load_typed(Q, qk_off + idx, dt);
            sm_k[idx] = synop_load_typed(K, qk_off + idx, dt);
            if (mode == 0ULL || mode == 2ULL || mode == 3ULL || mode == 5ULL) sm_a[idx] = synop_load_typed(alpha, a_off + idx, dt);
            if (mode == 5ULL) sm_r[idx] = synop_load_typed(readout, qk_off + idx, dt);
        }
        if (mode == 4ULL) {
            for (unsigned int idx = tid; idx < n_grp; idx += 128u) sm_a[idx] = synop_load_typed(alpha, a_off + idx, dt);
        }
        if (tid == 0u) {
            sm_scalars[0] = (mode == 1ULL) ? synop_load_typed(alpha, a_off, dt) : 1.0f;
            sm_scalars[1] = (mode != 0ULL) ? synop_load_typed(beta_erase, sc_bh_off + t, dt) : 0.0f;
            sm_scalars[2] = (mode == 5ULL) ? synop_load_typed(beta_write, sc_bh_off + t, dt) : sm_scalars[1];
        }
        __syncthreads();

        if (dv_col < DV) {
            float v_val = synop_load_typed(V, vo_bh_off + t * DV + dv_col, dt);
            float ks_dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int k_idx = lane + (unsigned int)(e * 32);
                if (k_idx < dk) {
                    float g = (mode == 1ULL) ? sm_scalars[0]
                            : (mode == 4ULL) ? sm_a[k_idx / (unsigned int)group_size]
                            : sm_a[k_idx];
                    s[e] *= g;
                    if (mode != 0ULL) ks_dot = fmaf(sm_k[k_idx], s[e], ks_dot);
                }
            }
            float delta = v_val;
            if (mode != 0ULL) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, off);
                delta = (mode == 5ULL) ? (sm_scalars[2] * v_val - sm_scalars[1] * ks_dot)
                                       : (sm_scalars[1] * (v_val - ks_dot));
            }
            float o_acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int k_idx = lane + (unsigned int)(e * 32);
                if (k_idx < dk) {
                    s[e] = fmaf(sm_k[k_idx], delta, s[e]);
                    float qv = (mode == 5ULL) ? (sm_q[k_idx] * sm_r[k_idx]) : sm_q[k_idx];
                    o_acc = fmaf(qv, s[e], o_acc);
                }
            }
            o_acc = warp_reduce_sum(o_acc);
            if (lane == 0u) synop_store_typed(O, vo_bh_off + t * DV + dv_col, o_acc, dt);
        }
        __syncthreads();
    }
    if (dv_col < DV) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) final_state[state_base + (unsigned long long)k_idx * DV + dv_col] = s[e];
        }
    }
}

// 2. Zero-Barrier Warp-Resident Mamba-2 SSD Forward Kernel (4 P-cols per warp, N <= 128)
__global__ void synop_mamba2_ssd_fwd(
    const void* __restrict__ X,
    const void* __restrict__ dt_in,
    const float* __restrict__ A_vec,
    const void* __restrict__ B_in,
    const void* __restrict__ C_in,
    const float* __restrict__ D_vec,
    const float* __restrict__ init_state,
    void* __restrict__ O,
    float* __restrict__ final_state,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long G,
    unsigned long long T,
    unsigned long long P,
    unsigned long long N,
    unsigned long long has_d,
    unsigned long long has_init,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= B_sz * H) return;
    unsigned long long b_idx = bh / H;
    unsigned long long h_idx = bh % H;
    unsigned long long g_idx = h_idx / (H / G);
    unsigned int lane = threadIdx.x;
    unsigned long long p0 = (unsigned long long)blockIdx.y * 4ULL;
    if (p0 >= P) return;

    unsigned int dt = (unsigned int)dt_u64;
    unsigned int n_dim = (unsigned int)N;
    float a_h = A_vec[h_idx];
    float d_h = has_d ? D_vec[h_idx] : 0.0f;

    bool p1_ok = (p0 + 1ULL) < P;
    bool p2_ok = (p0 + 2ULL) < P;
    bool p3_ok = (p0 + 3ULL) < P;

    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) { s0[e] = 0.0f; s1[e] = 0.0f; s2[e] = 0.0f; s3[e] = 0.0f; }

    unsigned long long state_base = bh * N * P;
    if (has_init) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int n_i = lane + (unsigned int)(e * 32);
            if (n_i < n_dim) {
                unsigned long long base = state_base + (unsigned long long)n_i * P + p0;
                s0[e] = init_state[base];
                if (p1_ok) s1[e] = init_state[base + 1ULL];
                if (p2_ok) s2[e] = init_state[base + 2ULL];
                if (p3_ok) s3[e] = init_state[base + 3ULL];
            }
        }
    }

    unsigned long long x_bh_off = bh * T * P;
    unsigned long long bc_bg_off = (b_idx * G + g_idx) * T * N;
    unsigned long long dt_bh_off = bh * T;

    for (unsigned long long t = 0ULL; t < T; ++t) {
        unsigned long long bc_off = bc_bg_off + t * N;
        unsigned long long xo_off = x_bh_off + t * P + p0;
        float dt_val = synop_load_typed(dt_in, dt_bh_off + t, dt);
        float decay = __expf(dt_val * a_h);
        float x0 = synop_load_typed(X, xo_off, dt);
        float x1 = p1_ok ? synop_load_typed(X, xo_off + 1ULL, dt) : 0.0f;
        float x2 = p2_ok ? synop_load_typed(X, xo_off + 2ULL, dt) : 0.0f;
        float x3 = p3_ok ? synop_load_typed(X, xo_off + 3ULL, dt) : 0.0f;
        float dx0 = dt_val * x0, dx1 = dt_val * x1, dx2 = dt_val * x2, dx3 = dt_val * x3;

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int n_i = lane + (unsigned int)(e * 32);
            if (n_i < n_dim) {
                float bv = synop_load_typed(B_in, bc_off + n_i, dt);
                float cv = synop_load_typed(C_in, bc_off + n_i, dt);
                s0[e] = fmaf(bv, dx0, s0[e] * decay);
                s1[e] = fmaf(bv, dx1, s1[e] * decay);
                s2[e] = fmaf(bv, dx2, s2[e] * decay);
                s3[e] = fmaf(bv, dx3, s3[e] * decay);
                y0 = fmaf(cv, s0[e], y0);
                y1 = fmaf(cv, s1[e], y1);
                y2 = fmaf(cv, s2[e], y2);
                y3 = fmaf(cv, s3[e], y3);
            }
        }
        y0 = warp_reduce_sum(y0);
        y1 = warp_reduce_sum(y1);
        y2 = warp_reduce_sum(y2);
        y3 = warp_reduce_sum(y3);
        if (lane == 0u) {
            synop_store_typed(O, xo_off, has_d ? fmaf(d_h, x0, y0) : y0, dt);
            if (p1_ok) synop_store_typed(O, xo_off + 1ULL, has_d ? fmaf(d_h, x1, y1) : y1, dt);
            if (p2_ok) synop_store_typed(O, xo_off + 2ULL, has_d ? fmaf(d_h, x2, y2) : y2, dt);
            if (p3_ok) synop_store_typed(O, xo_off + 3ULL, has_d ? fmaf(d_h, x3, y3) : y3, dt);
        }
    }

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int n_i = lane + (unsigned int)(e * 32);
        if (n_i < n_dim) {
            unsigned long long base = state_base + (unsigned long long)n_i * P + p0;
            final_state[base] = s0[e];
            if (p1_ok) final_state[base + 1ULL] = s1[e];
            if (p2_ok) final_state[base + 2ULL] = s2[e];
            if (p3_ok) final_state[base + 3ULL] = s3[e];
        }
    }
}

// 3a. DeepSeek MLA Fused Decode / Short-Q Kernel (0 HBM score scratch)
__global__ void synop_mla_dense_fwd(
    const void* __restrict__ q_nope,
    const void* __restrict__ q_pe,
    const void* __restrict__ c_kv,
    const void* __restrict__ k_pe,
    void* __restrict__ out,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long S_q,
    unsigned long long S_kv,
    unsigned long long D_c,
    unsigned long long D_r,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= B_sz * H) return;
    unsigned long long b_idx = bh / H;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long qi = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (qi >= S_q) return;

    unsigned int dt = (unsigned int)dt_u64;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned int dc = (unsigned int)D_c;
    unsigned int dr = (unsigned int)D_r;

    float qn[16], acc[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        unsigned int d = lane + (unsigned int)(e * 32);
        qn[e] = (d < dc) ? synop_load_typed(q_nope, (bh * S_q + qi) * D_c + d, dt) : 0.0f;
        acc[e] = 0.0f;
    }
    float qp[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int d = lane + (unsigned int)(e * 32);
        qp[e] = (d < dr) ? synop_load_typed(q_pe, (bh * S_q + qi) * D_r + d, dt) : 0.0f;
    }

    unsigned long long kv_limit = is_causal ? ((qi + 1ULL < S_kv) ? (qi + 1ULL) : S_kv) : S_kv;
    unsigned long long ckv_b_off = b_idx * S_kv * D_c;
    unsigned long long kpe_b_off = b_idx * S_kv * D_r;

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (unsigned long long ki = 0ULL; ki < kv_limit; ++ki) {
        float dot = 0.0f;
        unsigned long long c_off = ckv_b_off + ki * D_c;
        unsigned long long r_off = kpe_b_off + ki * D_r;
        float cv[16];
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            unsigned int d = lane + (unsigned int)(e * 32);
            if (d < dc) {
                float v = synop_load_typed(c_kv, c_off + d, dt);
                cv[e] = v;
                dot = fmaf(qn[e], v, dot);
            } else {
                cv[e] = 0.0f;
            }
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int d = lane + (unsigned int)(e * 32);
            if (d < dr) dot = fmaf(qp[e], synop_load_typed(k_pe, r_off + d, dt), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha_m = __expf(m_i - m_new);
        float p_val   = __expf(score - m_new);
        l_i = l_i * alpha_m + p_val;
        m_i = m_new;

        #pragma unroll
        for (int e = 0; e < 16; ++e) acc[e] = fmaf(p_val, cv[e], acc[e] * alpha_m);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    unsigned long long o_off = (bh * S_q + qi) * D_c;
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        unsigned int d = lane + (unsigned int)(e * 32);
        if (d < dc) synop_store_typed(out, o_off + d, acc[e] * inv_l, dt);
    }
}

// 3b. Fast Last-Dim Concat [rows, d1] + [rows, d2] -> [rows, d1 + d2] for 1-GEMM MLA Prefill!
__global__ void synop_mla_concat_last(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ out,
    unsigned long long rows,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long elem_u16
) {
    unsigned long long d_tot = d1 + d2;
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = rows * d_tot * elem_u16;
    if (idx >= total) return;
    unsigned long long r = idx / (d_tot * elem_u16);
    unsigned long long c = idx % (d_tot * elem_u16);
    unsigned long long d1_u = d1 * elem_u16;
    if (c < d1_u) {
        out[idx] = a[r * d1_u + c];
    } else {
        out[idx] = b[r * (d2 * elem_u16) + (c - d1_u)];
    }
}

// 3c. In-Place MLA Prefill Softmax: S = softmax(scale * S + causal_mask) -> overwrites S in-place!
__global__ void synop_mla_scale_masked_softmax_inplace(
    void* __restrict__ S_inout,
    unsigned long long total_rows,
    unsigned long long S_q,
    unsigned long long S_kv,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= total_rows) return;
    unsigned long long qi = row % S_q;
    unsigned long long valid = is_causal ? ((qi + 1ULL < S_kv) ? (qi + 1ULL) : S_kv) : S_kv;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float scale = __uint_as_float((unsigned int)scale_bits);

    __shared__ float sm[8];
    unsigned long long base = row * S_kv;

    if (S_kv <= 2048ULL) {
        float vals[8];
        int cnt = 0;
        float lmax = -3.402823466e+38f;
        for (unsigned long long j = tid; j < valid; j += 256ULL) {
            float v = synop_load_typed(S_inout, base + j, dt) * scale;
            vals[cnt++] = v;
            lmax = fmaxf(lmax, v);
        }
        lmax = warp_reduce_max(lmax);
        if (lane == 0u) sm[wid] = lmax;
        __syncthreads();
        if (wid == 0u) {
            float m = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0u) sm[0] = m;
        }
        __syncthreads();
        float rmax = sm[0];
        float lsum = 0.0f;
        for (int i = 0; i < cnt; ++i) {
            float e = __expf(vals[i] - rmax);
            vals[i] = e;
            lsum += e;
        }
        lsum = warp_reduce_sum(lsum);
        if (lane == 0u) sm[wid] = lsum;
        __syncthreads();
        if (wid == 0u) {
            float s = (lane < 8u) ? sm[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0u) sm[0] = s;
        }
        __syncthreads();
        float inv = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
        int idx = 0;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL) {
            float p = (j < valid) ? (vals[idx++] * inv) : 0.0f;
            synop_store_typed(S_inout, base + j, p, dt);
        }
    } else {
        float lmax = -3.402823466e+38f;
        for (unsigned long long j = tid; j < valid; j += 256ULL) {
            lmax = fmaxf(lmax, synop_load_typed(S_inout, base + j, dt) * scale);
        }
        lmax = warp_reduce_max(lmax);
        if (lane == 0u) sm[wid] = lmax;
        __syncthreads();
        if (wid == 0u) {
            float m = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0u) sm[0] = m;
        }
        __syncthreads();
        float rmax = sm[0];
        float lsum = 0.0f;
        for (unsigned long long j = tid; j < valid; j += 256ULL) {
            lsum += __expf(synop_load_typed(S_inout, base + j, dt) * scale - rmax);
        }
        lsum = warp_reduce_sum(lsum);
        if (lane == 0u) sm[wid] = lsum;
        __syncthreads();
        if (wid == 0u) {
            float s = (lane < 8u) ? sm[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0u) sm[0] = s;
        }
        __syncthreads();
        float inv = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL) {
            float p = (j < valid) ? (__expf(synop_load_typed(S_inout, base + j, dt) * scale - rmax) * inv) : 0.0f;
            synop_store_typed(S_inout, base + j, p, dt);
        }
    }
}

// 4. GDP Linear-Attention (Gated Delta Product — Householder Product Rank-n_h Update):
//    For each token t:
//      S <- alpha_t * S
//      for j in 0..NH:
//        S <- S + beta_{t,j} * k_{t,j} * (v_{t,j} - k_{t,j}^T S)^T
//      o_t = q_t^T S
// Shapes:
//   Q: [B, H, T, DK], K: [B, H, T, NH, DK], V: [B, H, T, NH, DV]
//   alpha: [B, H, T] (scalar) or [B, H, T, DK] (per-channel, is_ch_alpha=1)
//   beta: [B, H, T, NH], init_state: [B, H, DK, DV] (F32, optional)
//   O: [B, H, T, DV], final_state: [B, H, DK, DV] (F32)
// Grid: (B * H, ceil(DV / 4)), Block: (32, 1) — Zero-Barrier 4-V-col/warp register-resident (DK <= 128)!
__global__ void synop_gdp_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ alpha,
    const void* __restrict__ beta,
    const float* __restrict__ init_state,
    void* __restrict__ O,
    float* __restrict__ final_state,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long NH,
    unsigned long long DK,
    unsigned long long DV,
    unsigned long long is_ch_alpha,
    unsigned long long has_init,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned long long dv0 = (unsigned long long)blockIdx.y * 4ULL;
    if (dv0 >= DV) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int dk = (unsigned int)DK;

    bool v1_ok = (dv0 + 1ULL) < DV;
    bool v2_ok = (dv0 + 2ULL) < DV;
    bool v3_ok = (dv0 + 3ULL) < DV;

    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) { s0[e] = 0.0f; s1[e] = 0.0f; s2[e] = 0.0f; s3[e] = 0.0f; }

    unsigned long long state_base = bh * DK * DV;
    if (has_init) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                unsigned long long base = state_base + (unsigned long long)k_idx * DV + dv0;
                s0[e] = init_state[base];
                if (v1_ok) s1[e] = init_state[base + 1ULL];
                if (v2_ok) s2[e] = init_state[base + 2ULL];
                if (v3_ok) s3[e] = init_state[base + 3ULL];
            }
        }
    }

    for (unsigned long long t = 0ULL; t < T; ++t) {
        // 1. Apply scalar or per-channel decay: S <- alpha_t * S
        float a_sc = is_ch_alpha ? 1.0f : synop_load_typed(alpha, bh * T + t, dt);
        unsigned long long a_ch_off = (bh * T + t) * DK;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                float g = is_ch_alpha ? synop_load_typed(alpha, a_ch_off + k_idx, dt) : a_sc;
                s0[e] *= g; s1[e] *= g; s2[e] *= g; s3[e] *= g;
            }
        }

        // 2. Apply NH sequential generalized Householder delta updates
        for (unsigned long long j = 0ULL; j < NH; ++j) {
            unsigned long long step_idx = (bh * T + t) * NH + j;
            unsigned long long k_off = step_idx * DK;
            unsigned long long v_off = step_idx * DV + dv0;
            float b_tj = synop_load_typed(beta, step_idx, dt);
            float v0 = synop_load_typed(V, v_off, dt);
            float v1 = v1_ok ? synop_load_typed(V, v_off + 1ULL, dt) : 0.0f;
            float v2 = v2_ok ? synop_load_typed(V, v_off + 2ULL, dt) : 0.0f;
            float v3 = v3_ok ? synop_load_typed(V, v_off + 3ULL, dt) : 0.0f;

            float kv[4];
            float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int k_idx = lane + (unsigned int)(e * 32);
                if (k_idx < dk) {
                    kv[e] = synop_load_typed(K, k_off + k_idx, dt);
                    ks0 = fmaf(kv[e], s0[e], ks0);
                    ks1 = fmaf(kv[e], s1[e], ks1);
                    ks2 = fmaf(kv[e], s2[e], ks2);
                    ks3 = fmaf(kv[e], s3[e], ks3);
                } else {
                    kv[e] = 0.0f;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ks0 += __shfl_xor_sync(0xFFFFFFFFu, ks0, off);
                ks1 += __shfl_xor_sync(0xFFFFFFFFu, ks1, off);
                ks2 += __shfl_xor_sync(0xFFFFFFFFu, ks2, off);
                ks3 += __shfl_xor_sync(0xFFFFFFFFu, ks3, off);
            }
            float d0 = b_tj * (v0 - ks0);
            float d1 = b_tj * (v1 - ks1);
            float d2 = b_tj * (v2 - ks2);
            float d3 = b_tj * (v3 - ks3);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                s0[e] = fmaf(kv[e], d0, s0[e]);
                s1[e] = fmaf(kv[e], d1, s1[e]);
                s2[e] = fmaf(kv[e], d2, s2[e]);
                s3[e] = fmaf(kv[e], d3, s3[e]);
            }
        }

        // 3. Query readout: o_t = q_t^T S
        unsigned long long q_off = (bh * T + t) * DK;
        unsigned long long o_off = (bh * T + t) * DV + dv0;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                float qv = synop_load_typed(Q, q_off + k_idx, dt);
                o0 = fmaf(qv, s0[e], o0);
                o1 = fmaf(qv, s1[e], o1);
                o2 = fmaf(qv, s2[e], o2);
                o3 = fmaf(qv, s3[e], o3);
            }
        }
        o0 = warp_reduce_sum(o0);
        o1 = warp_reduce_sum(o1);
        o2 = warp_reduce_sum(o2);
        o3 = warp_reduce_sum(o3);
        if (lane == 0u) {
            synop_store_typed(O, o_off, o0, dt);
            if (v1_ok) synop_store_typed(O, o_off + 1ULL, o1, dt);
            if (v2_ok) synop_store_typed(O, o_off + 2ULL, o2, dt);
            if (v3_ok) synop_store_typed(O, o_off + 3ULL, o3, dt);
        }
    }

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int k_idx = lane + (unsigned int)(e * 32);
        if (k_idx < dk) {
            unsigned long long base = state_base + (unsigned long long)k_idx * DV + dv0;
            final_state[base] = s0[e];
            if (v1_ok) final_state[base + 1ULL] = s1[e];
            if (v2_ok) final_state[base + 2ULL] = s2[e];
            if (v3_ok) final_state[base + 3ULL] = s3[e];
        }
    }
}

// ============================================================================
// Backward Kernels: GLA, Gated DeltaNet, Mamba-2 SSD
// ============================================================================

// B1. GLA Backward: Grid (BH, Dv), Block 32 (supports Dk <= 128)
//     S_hist scratch: [BH, Dv, T, Dk] (F32)
// B1. Chunked-Checkpointed GLA Backward: Grid (BH, Dv), Block 32 (supports Dk <= 128)
// Saves 16x VRAM by checkpointing S only every 16 steps in S_ckpt[BH, Dv, ceil(T/16), Dk]
// and recomputing each 16-step chunk in 8.7 KB shared memory!
__global__ void synop_gla_bwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ G,
    const void* __restrict__ dO,
    float* __restrict__ S_ckpt,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    void* __restrict__ dV,
    float* __restrict__ dG,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long Dk,
    unsigned long long Dv,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    unsigned long long j  = (unsigned long long)blockIdx.y;
    if (bh >= bh_total || j >= Dv) return;
    unsigned int lane = threadIdx.x;
    unsigned int dk = (unsigned int)Dk;
    unsigned int dt = (unsigned int)dt_u64;
    const unsigned long long CHUNK = 16ULL;
    unsigned long long n_chunks = (T + CHUNK - 1ULL) / CHUNK;
    unsigned long long ckpt_base = (bh * Dv + j) * n_chunks * Dk;

    __shared__ float sm_s[17 * 128];

    // Forward pass: record S at chunk boundaries only (16x less HBM traffic & VRAM!)
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long t = 0ULL; t < T; ++t) {
        if ((t & 15ULL) == 0ULL) {
            unsigned long long c = t >> 4;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) S_ckpt[ckpt_base + c * Dk + i] = s[e];
            }
        }
        unsigned long long qk_off = (bh * T + t) * Dk;
        float vv = synop_load_typed(V, (bh * T + t) * Dv + j, dt);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int i = lane + (unsigned int)(e * 32);
            if (i < dk) {
                float gv = synop_load_typed(G, qk_off + i, dt);
                float kv = synop_load_typed(K, qk_off + i, dt);
                s[e] = fmaf(kv, vv, s[e] * gv);
            }
        }
    }

    // Backward pass: chunk-by-chunk recompute in SMEM -> reverse recurrence
    float ds[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (long long c = (long long)n_chunks - 1; c >= 0; --c) {
        unsigned long long t0 = (unsigned long long)c * CHUNK;
        unsigned long long clen = (t0 + CHUNK <= T) ? CHUNK : (T - t0);
        // Load chunk start state into sm_s[0]
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int i = lane + (unsigned int)(e * 32);
            if (i < dk) {
                s[e] = S_ckpt[ckpt_base + (unsigned long long)c * Dk + i];
                sm_s[i] = s[e];
            }
        }
        // Recompute forward states for this chunk into sm_s[1..clen]
        for (unsigned long long k_step = 0ULL; k_step < clen; ++k_step) {
            unsigned long long tu = t0 + k_step;
            unsigned long long qk_off = (bh * T + tu) * Dk;
            float vv = synop_load_typed(V, (bh * T + tu) * Dv + j, dt);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    float gv = synop_load_typed(G, qk_off + i, dt);
                    float kv = synop_load_typed(K, qk_off + i, dt);
                    s[e] = fmaf(kv, vv, s[e] * gv);
                    sm_s[(k_step + 1ULL) * 128ULL + i] = s[e];
                }
            }
        }
        // Reverse recurrence within chunk using SMEM (0 HBM state reads!)
        for (long long k_step = (long long)clen - 1; k_step >= 0; --k_step) {
            unsigned long long ku = (unsigned long long)k_step;
            unsigned long long tu = t0 + ku;
            unsigned long long qk_off = (bh * T + tu) * Dk;
            unsigned long long vo_off = (bh * T + tu) * Dv + j;
            float dov = synop_load_typed(dO, vo_off, dt);
            float vv  = synop_load_typed(V, vo_off, dt);
            float dv_acc = 0.0f;

            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    float qv = synop_load_typed(Q, qk_off + i, dt);
                    float kv = synop_load_typed(K, qk_off + i, dt);
                    float gv = synop_load_typed(G, qk_off + i, dt);
                    float st = sm_s[(ku + 1ULL) * 128ULL + i];
                    float s_prev = sm_s[ku * 128ULL + i];

                    float ds_cur = fmaf(qv, dov, ds[e]);
                    atomicAdd(&dQ[qk_off + i], st * dov);
                    atomicAdd(&dK[qk_off + i], ds_cur * vv);
                    atomicAdd(&dG[qk_off + i], ds_cur * s_prev);
                    dv_acc = fmaf(ds_cur, kv, dv_acc);
                    ds[e] = ds_cur * gv;
                }
            }
            dv_acc = warp_reduce_sum(dv_acc);
            if (lane == 0u) synop_store_typed(dV, vo_off, dv_acc, dt);
        }
    }
}

// B2. Chunked-Checkpointed Gated DeltaNet Backward: Grid (BH, Dv), Block 32 (supports Dk <= 128)
__global__ void synop_gated_deltanet_bwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ Alpha,
    const void* __restrict__ Beta,
    const void* __restrict__ dO,
    float* __restrict__ S_ckpt,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    void* __restrict__ dV,
    float* __restrict__ dAlpha,
    float* __restrict__ dBeta,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long Dk,
    unsigned long long Dv,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    unsigned long long j  = (unsigned long long)blockIdx.y;
    if (bh >= bh_total || j >= Dv) return;
    unsigned int lane = threadIdx.x;
    unsigned int dk = (unsigned int)Dk;
    unsigned int dt = (unsigned int)dt_u64;
    const unsigned long long CHUNK = 16ULL;
    unsigned long long n_chunks = (T + CHUNK - 1ULL) / CHUNK;
    unsigned long long ckpt_base = (bh * Dv + j) * n_chunks * Dk;

    __shared__ float sm_s[17 * 128];

    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long t = 0ULL; t < T; ++t) {
        if ((t & 15ULL) == 0ULL) {
            unsigned long long c = t >> 4;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) S_ckpt[ckpt_base + c * Dk + i] = s[e];
            }
        }
        unsigned long long qk_off = (bh * T + t) * Dk;
        unsigned long long sc_off = bh * T + t;
        float av = synop_load_typed(Alpha, sc_off, dt);
        float bv = synop_load_typed(Beta, sc_off, dt);
        float vv = synop_load_typed(V, (bh * T + t) * Dv + j, dt);
        float ks = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int i = lane + (unsigned int)(e * 32);
            if (i < dk) {
                s[e] *= av;
                ks = fmaf(synop_load_typed(K, qk_off + i, dt), s[e], ks);
            }
        }
        ks = warp_reduce_sum(ks);
        ks = __shfl_sync(0xFFFFFFFFu, ks, 0);
        float delta = bv * (vv - ks);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int i = lane + (unsigned int)(e * 32);
            if (i < dk) {
                s[e] = fmaf(synop_load_typed(K, qk_off + i, dt), delta, s[e]);
            }
        }
    }

    float ds[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (long long c = (long long)n_chunks - 1; c >= 0; --c) {
        unsigned long long t0 = (unsigned long long)c * CHUNK;
        unsigned long long clen = (t0 + CHUNK <= T) ? CHUNK : (T - t0);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int i = lane + (unsigned int)(e * 32);
            if (i < dk) {
                s[e] = S_ckpt[ckpt_base + (unsigned long long)c * Dk + i];
                sm_s[i] = s[e];
            }
        }
        for (unsigned long long k_step = 0ULL; k_step < clen; ++k_step) {
            unsigned long long tu = t0 + k_step;
            unsigned long long qk_off = (bh * T + tu) * Dk;
            unsigned long long sc_off = bh * T + tu;
            float av = synop_load_typed(Alpha, sc_off, dt);
            float bv = synop_load_typed(Beta, sc_off, dt);
            float vv = synop_load_typed(V, (bh * T + tu) * Dv + j, dt);
            float ks = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    s[e] *= av;
                    ks = fmaf(synop_load_typed(K, qk_off + i, dt), s[e], ks);
                }
            }
            ks = warp_reduce_sum(ks);
            ks = __shfl_sync(0xFFFFFFFFu, ks, 0);
            float delta = bv * (vv - ks);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    s[e] = fmaf(synop_load_typed(K, qk_off + i, dt), delta, s[e]);
                    sm_s[(k_step + 1ULL) * 128ULL + i] = s[e];
                }
            }
        }
        for (long long k_step = (long long)clen - 1; k_step >= 0; --k_step) {
            unsigned long long ku = (unsigned long long)k_step;
            unsigned long long tu = t0 + ku;
            unsigned long long qk_off = (bh * T + tu) * Dk;
            unsigned long long sc_off = bh * T + tu;
            unsigned long long vo_off = (bh * T + tu) * Dv + j;
            float av = synop_load_typed(Alpha, sc_off, dt);
            float bv = synop_load_typed(Beta, sc_off, dt);
            float vv = synop_load_typed(V, vo_off, dt);
            float dov = synop_load_typed(dO, vo_off, dt);

            float kv[4], sp[4], stilde[4], ds_cur[4];
            float ks = 0.0f, c_val = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    float qv = synop_load_typed(Q, qk_off + i, dt);
                    kv[e] = synop_load_typed(K, qk_off + i, dt);
                    float st = sm_s[(ku + 1ULL) * 128ULL + i];
                    sp[e] = sm_s[ku * 128ULL + i];
                    stilde[e] = av * sp[e];
                    ks = fmaf(kv[e], stilde[e], ks);
                    ds_cur[e] = fmaf(qv, dov, ds[e]);
                    c_val = fmaf(ds_cur[e], kv[e], c_val);
                    atomicAdd(&dQ[qk_off + i], st * dov);
                } else {
                    kv[e] = 0.0f; sp[e] = 0.0f; stilde[e] = 0.0f; ds_cur[e] = 0.0f;
                }
            }
            ks = warp_reduce_sum(ks); ks = __shfl_sync(0xFFFFFFFFu, ks, 0);
            c_val = warp_reduce_sum(c_val); c_val = __shfl_sync(0xFFFFFFFFu, c_val, 0);

            float delta = bv * (vv - ks);
            float dp = -bv * c_val;
            float da_acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int i = lane + (unsigned int)(e * 32);
                if (i < dk) {
                    float dk_val = fmaf(ds_cur[e], delta, dp * stilde[e]);
                    atomicAdd(&dK[qk_off + i], dk_val);
                    float d_stilde = fmaf(dp, kv[e], ds_cur[e]);
                    da_acc = fmaf(d_stilde, sp[e], da_acc);
                    ds[e] = av * d_stilde;
                }
            }
            da_acc = warp_reduce_sum(da_acc);
            if (lane == 0u) {
                synop_store_typed(dV, vo_off, bv * c_val, dt);
                atomicAdd(&dBeta[sc_off], c_val * (vv - ks));
                atomicAdd(&dAlpha[sc_off], da_acc);
            }
        }
    }
}

// B3. Mamba-2 SSD Backward: Grid (BH, P), Block 32 (supports N <= 128)
__global__ void synop_mamba2_ssd_bwd(
    const void* __restrict__ X,
    const void* __restrict__ DT,
    const float* __restrict__ A,
    const void* __restrict__ B_in,
    const void* __restrict__ C_in,
    const float* __restrict__ D_in,
    const void* __restrict__ dY,
    float* __restrict__ S_hist,
    void* __restrict__ dX,
    float* __restrict__ dDT,
    float* __restrict__ dA,
    float* __restrict__ dB,
    float* __restrict__ dC,
    float* __restrict__ dD,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long G,
    unsigned long long T,
    unsigned long long P,
    unsigned long long N,
    unsigned long long has_d,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    unsigned long long pj = (unsigned long long)blockIdx.y;
    if (bh >= B_sz * H || pj >= P) return;
    unsigned int lane = threadIdx.x;
    unsigned int n_dim = (unsigned int)N;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long bi = bh / H, hi = bh % H;
    unsigned long long gi = hi / (H / G);
    float a_h = A[hi];
    float d_h = has_d ? D_in[hi] : 0.0f;
    unsigned long long hist_base = (bh * P + pj) * T * N;

    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long t = 0ULL; t < T; ++t) {
        float dtv = synop_load_typed(DT, bh * T + t, dt);
        float xv  = synop_load_typed(X, (bh * T + t) * P + pj, dt);
        float decay = __expf(dtv * a_h);
        float dx_in = dtv * xv;
        unsigned long long bc_off = ((bi * G + gi) * T + t) * N;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int ni = lane + (unsigned int)(e * 32);
            if (ni < n_dim) {
                s[e] = fmaf(synop_load_typed(B_in, bc_off + ni, dt), dx_in, s[e] * decay);
                S_hist[hist_base + t * N + ni] = s[e];
            }
        }
    }

    float ds[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float da_total = 0.0f, dd_total = 0.0f;
    for (long long t = (long long)T - 1; t >= 0; --t) {
        unsigned long long tu = (unsigned long long)t;
        float dtv = synop_load_typed(DT, bh * T + tu, dt);
        float xv  = synop_load_typed(X, (bh * T + tu) * P + pj, dt);
        float dyv = synop_load_typed(dY, (bh * T + tu) * P + pj, dt);
        float decay = __expf(dtv * a_h);
        unsigned long long bc_off = ((bi * G + gi) * T + tu) * N;
        if (has_d && lane == 0u) dd_total = fmaf(xv, dyv, dd_total);

        float u_acc = 0.0f, dgam_acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int ni = lane + (unsigned int)(e * 32);
            if (ni < n_dim) {
                float bv = synop_load_typed(B_in, bc_off + ni, dt);
                float cv = synop_load_typed(C_in, bc_off + ni, dt);
                float st = S_hist[hist_base + tu * N + ni];
                float sp = (t > 0) ? S_hist[hist_base + (tu - 1ULL) * N + ni] : 0.0f;
                float ds_cur = fmaf(cv, dyv, ds[e]);
                atomicAdd(&dC[bc_off + ni], st * dyv);
                atomicAdd(&dB[bc_off + ni], ds_cur * dtv * xv);
                u_acc = fmaf(ds_cur, bv, u_acc);
                dgam_acc = fmaf(ds_cur, sp, dgam_acc);
                ds[e] = ds_cur * decay;
            }
        }
        u_acc = warp_reduce_sum(u_acc);
        dgam_acc = warp_reduce_sum(dgam_acc);
        if (lane == 0u) {
            float dx_out = fmaf(dtv, u_acc, has_d ? (d_h * dyv) : 0.0f);
            synop_store_typed(dX, (bh * T + tu) * P + pj, dx_out, dt);
            float ddt_val = fmaf(xv, u_acc, dgam_acc * decay * a_h);
            atomicAdd(&dDT[bh * T + tu], ddt_val);
            da_total = fmaf(dgam_acc * decay, dtv, da_total);
        }
    }
    if (lane == 0u) {
        atomicAdd(&dA[hi], da_total);
        if (has_d) atomicAdd(&dD[hi], dd_total);
    }
}

} // extern "C"
