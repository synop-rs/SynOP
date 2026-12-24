// Next-Generation Sequence Architecture Fused CUDA Kernels:
//   1. `synop_delta_seq_fwd`: Unified register-resident warp-cooperative kernel for
//      - mode 0: GLA (Gated Linear Attention)
//      - mode 1: Gated DeltaNet (GDN)
//      - mode 2: Kimi Delta Attention (KDA)
//      - mode 3: Complex-KDA (CKDA: signed alpha in [-1, 1], extended beta in [0, 2], H_t D_t)
//      - mode 4: Solar Delta Attention (FlashSDA: channel-grouped decay alpha_grp[k / group_size])
//      - mode 5: Muir (decoupled erase/write gating + matched-filter readout gate)
//   2. `synop_mamba2_ssd_fwd`: Mamba-2 Structured State-Space Duality (register-resident state)
//   3. `synop_mla_dense_fwd`: DeepSeek Multi-Head Latent Attention (absorbed latent + decoupled RoPE)
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. Unified Gated Delta Family Forward Kernel
// Shapes:
//   Q: [B, H, T, DK], K: [B, H, T, DK], V: [B, H, T, DV], O: [B, H, T, DV]
//   alpha:
//     mode 1 (GDN):        [B, H, T]          (1 scalar/step)
//     mode 4 (SolarDelta): [B, H, T, N_GRP]   (N_GRP = ceil(DK / group_size))
//     modes 0,2,3,5:       [B, H, T, DK]      (per-channel)
//   beta_erase: [B, H, T] (unused for mode 0 GLA; shared beta for modes 1..4; erase gate for mode 5 Muir)
//   beta_write: [B, H, T] (used only for mode 5 Muir)
//   readout:    [B, H, T, DK] (used only for mode 5 Muir matched-filter readout)
//   init_state: [B, H, DK, DV] (F32, optional; pass dummy + has_init=0 if absent)
//   final_state:[B, H, DK, DV] (F32)
// Grid: (B * H, ceil(DV / 4)), Block: (32, 4) — 4 warps share Q/K/alpha/readout in SMEM!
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
    unsigned int lane = threadIdx.x;       // 0..31 (partitions DK)
    unsigned int wid  = threadIdx.y;       // 0..3  (4 V columns per CTA)
    unsigned int tid  = wid * 32u + lane;  // 0..127
    unsigned long long dv_col = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int dk = (unsigned int)DK;
    unsigned int n_grp = (mode == 4ULL) ? (unsigned int)((DK + group_size - 1ULL) / group_size) : dk;

    // Shared memory caches for Q_t, K_t, alpha_t, readout_t (shared across all 4 warps -> 4x HBM savings)
    __shared__ float sm_q[256];
    __shared__ float sm_k[256];
    __shared__ float sm_a[256];
    __shared__ float sm_r[256];
    __shared__ float sm_scalars[3]; // [0]=alpha_scalar (GDN), [1]=beta_e, [2]=beta_w

    // Register-resident state column s[0..7] for this warp's dv_col (supports DK <= 256)
    float s[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = 0.0f;

    unsigned long long state_base = bh * DK * DV;
    if (has_init && dv_col < DV) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                s[e] = init_state[state_base + (unsigned long long)k_idx * DV + dv_col];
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

        // Cooperative coalesced load of Q_t, K_t, alpha_t, readout_t into SMEM
        for (unsigned int idx = tid; idx < dk; idx += 128u) {
            sm_q[idx] = synop_load_typed(Q, qk_off + idx, dt);
            sm_k[idx] = synop_load_typed(K, qk_off + idx, dt);
            if (mode == 0ULL || mode == 2ULL || mode == 3ULL || mode == 5ULL) {
                sm_a[idx] = synop_load_typed(alpha, a_off + idx, dt);
            }
            if (mode == 5ULL) {
                sm_r[idx] = synop_load_typed(readout, qk_off + idx, dt);
            }
        }
        if (mode == 4ULL) {
            for (unsigned int idx = tid; idx < n_grp; idx += 128u) {
                sm_a[idx] = synop_load_typed(alpha, a_off + idx, dt);
            }
        }
        if (tid == 0u) {
            sm_scalars[0] = (mode == 1ULL) ? synop_load_typed(alpha, a_off, dt) : 1.0f;
            sm_scalars[1] = (mode != 0ULL) ? synop_load_typed(beta_erase, sc_bh_off + t, dt) : 0.0f;
            sm_scalars[2] = (mode == 5ULL) ? synop_load_typed(beta_write, sc_bh_off + t, dt) : sm_scalars[1];
        }
        __syncthreads();

        if (dv_col < DV) {
            float v_val = synop_load_typed(V, vo_bh_off + t * DV + dv_col, dt);
            float beta_e = sm_scalars[1];
            float beta_w = sm_scalars[2];
            float a_sc   = sm_scalars[0];

            // Step A: Apply diagonal / scalar / grouped decay: s <- D_t * s
            // and accumulate k_t^T * (D_t * s) for delta-rule modes (modes 1..5).
            float ks_dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int k_idx = lane + (unsigned int)(e * 32);
                if (k_idx < dk) {
                    float g = (mode == 1ULL) ? a_sc
                            : (mode == 4ULL) ? sm_a[k_idx / (unsigned int)group_size]
                            : sm_a[k_idx];
                    float sv = s[e] * g;
                    s[e] = sv;
                    if (mode != 0ULL) {
                        ks_dot = fmaf(sm_k[k_idx], sv, ks_dot);
                    }
                }
            }

            if (mode == 0ULL) {
                // GLA: s_i += k_i * v_j; o_j = sum_i q_i * s_i
                float o_acc = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned int k_idx = lane + (unsigned int)(e * 32);
                    if (k_idx < dk) {
                        float sv = fmaf(sm_k[k_idx], v_val, s[e]);
                        s[e] = sv;
                        o_acc = fmaf(sm_q[k_idx], sv, o_acc);
                    }
                }
                o_acc = warp_reduce_sum(o_acc);
                if (lane == 0u) {
                    synop_store_typed(O, vo_bh_off + t * DV + dv_col, o_acc, dt);
                }
            } else {
                // Warp-wide sum for k_t^T (D_t s) broadcast to all 32 lanes
                ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, 16);
                ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, 8);
                ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, 4);
                ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, 2);
                ks_dot += __shfl_xor_sync(0xFFFFFFFFu, ks_dot, 1);

                // Delta / Householder / Muir rank-1 update:
                //   Modes 1..4: delta = beta * (v_j - ks_dot)
                //   Mode 5 (Muir): delta = beta_write * v_j - beta_erase * ks_dot
                float delta = (mode == 5ULL)
                    ? (beta_w * v_val - beta_e * ks_dot)
                    : (beta_e * (v_val - ks_dot));

                float o_acc = 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    unsigned int k_idx = lane + (unsigned int)(e * 32);
                    if (k_idx < dk) {
                        float sv = fmaf(sm_k[k_idx], delta, s[e]);
                        s[e] = sv;
                        float qv = (mode == 5ULL) ? (sm_q[k_idx] * sm_r[k_idx]) : sm_q[k_idx];
                        o_acc = fmaf(qv, sv, o_acc);
                    }
                }
                o_acc = warp_reduce_sum(o_acc);
                if (lane == 0u) {
                    synop_store_typed(O, vo_bh_off + t * DV + dv_col, o_acc, dt);
                }
            }
        }
        __syncthreads();
    }

    if (dv_col < DV) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int k_idx = lane + (unsigned int)(e * 32);
            if (k_idx < dk) {
                final_state[state_base + (unsigned long long)k_idx * DV + dv_col] = s[e];
            }
        }
    }
}

// 2. Mamba-2 Structured State-Space Duality (SSD) Forward Kernel
// Shapes:
//   X: [B, H, T, P], dt: [B, H, T], A: [H], B_in: [B, G, T, N], C_in: [B, G, T, N], D: [H] (optional)
//   O: [B, H, T, P], final_state: [B, H, N, P] (F32)
// Grid: (B * H, ceil(P / 4)), Block: (32, 4) — supports N <= 256 purely in registers!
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
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long p_col = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int n_dim = (unsigned int)N;

    __shared__ float sm_b[256];
    __shared__ float sm_c[256];
    __shared__ float sm_decay;
    __shared__ float sm_dt;

    float a_h = A_vec[h_idx];
    float d_h = has_d ? D_vec[h_idx] : 0.0f;

    float s[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = 0.0f;

    unsigned long long state_base = bh * N * P;
    if (has_init && p_col < P) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int n_i = lane + (unsigned int)(e * 32);
            if (n_i < n_dim) {
                s[e] = init_state[state_base + (unsigned long long)n_i * P + p_col];
            }
        }
    }

    unsigned long long x_bh_off = bh * T * P;
    unsigned long long bc_bg_off = (b_idx * G + g_idx) * T * N;
    unsigned long long dt_bh_off = bh * T;

    for (unsigned long long t = 0ULL; t < T; ++t) {
        unsigned long long bc_off = bc_bg_off + t * N;
        for (unsigned int idx = tid; idx < n_dim; idx += 128u) {
            sm_b[idx] = synop_load_typed(B_in, bc_off + idx, dt);
            sm_c[idx] = synop_load_typed(C_in, bc_off + idx, dt);
        }
        if (tid == 0u) {
            float dt_val = synop_load_typed(dt_in, dt_bh_off + t, dt);
            sm_dt = dt_val;
            sm_decay = __expf(dt_val * a_h);
        }
        __syncthreads();

        if (p_col < P) {
            float x_val = synop_load_typed(X, x_bh_off + t * P + p_col, dt);
            float dx = sm_dt * x_val;
            float decay = sm_decay;
            float y_acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                unsigned int n_i = lane + (unsigned int)(e * 32);
                if (n_i < n_dim) {
                    float sv = fmaf(sm_b[n_i], dx, s[e] * decay);
                    s[e] = sv;
                    y_acc = fmaf(sm_c[n_i], sv, y_acc);
                }
            }
            y_acc = warp_reduce_sum(y_acc);
            if (lane == 0u) {
                float out_v = has_d ? fmaf(d_h, x_val, y_acc) : y_acc;
                synop_store_typed(O, x_bh_off + t * P + p_col, out_v, dt);
            }
        }
        __syncthreads();
    }

    if (p_col < P) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int n_i = lane + (unsigned int)(e * 32);
            if (n_i < n_dim) {
                final_state[state_base + (unsigned long long)n_i * P + p_col] = s[e];
            }
        }
    }
}

// 3. DeepSeek Multi-Head Latent Attention (MLA) Dense Absorbed Forward Kernel
// Zero K/V expansion in HBM! Directly attends over compressed latent `c_kv` + decoupled RoPE `k_pe`.
// Shapes:
//   q_nope: [B, H, S_q, D_c] (already absorbed with W_UK^T)
//   q_pe:   [B, H, S_q, D_r]
//   c_kv:   [B, S_kv, D_c]   (shared across all H heads!)
//   k_pe:   [B, S_kv, D_r]   (shared across all H heads!)
//   out:    [B, H, S_q, D_c] (latent output before W_UV)
// Grid: (B * H, ceil(S_q / 4)), Block: (32, 4) — 1 warp per query token, D_c <= 512, D_r <= 128!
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

    // Load q_nope (up to 512 = 16 per lane) and q_pe (up to 128 = 4 per lane) into registers
    float qn[16];
    float acc[16];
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
            if (d < dr) {
                dot = fmaf(qp[e], synop_load_typed(k_pe, r_off + d, dt), dot);
            }
        }
        // Warp-wide dot product broadcast
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);

        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha_m = __expf(m_i - m_new);
        float p_val   = __expf(score - m_new);
        l_i = l_i * alpha_m + p_val;
        m_i = m_new;

        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            acc[e] = fmaf(p_val, cv[e], acc[e] * alpha_m);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    unsigned long long o_off = (bh * S_q + qi) * D_c;
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        unsigned int d = lane + (unsigned int)(e * 32);
        if (d < dc) {
            synop_store_typed(out, o_off + d, acc[e] * inv_l, dt);
        }
    }
}

} // extern "C"
