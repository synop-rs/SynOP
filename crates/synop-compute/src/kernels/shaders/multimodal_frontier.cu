extern "C" {

// 1. Hierarchical Radial Spatiotemporal Sparse Attention (`O(N log N)` for 3D `(T, S)` sequences).
//    1 warp (32 threads) per `(batch, head_q, q_idx)` row via grid-stride loop; arbitrary `head_dim`.
__global__ void synop_radial_spatiotemporal_attn(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long frames,
    unsigned long long spatial_tokens,
    unsigned long long head_dim,
    unsigned long long base_band_width,
    unsigned long long causal_temporal,
    unsigned long long scale_bits
) {
    unsigned long long n = frames * spatial_tokens;
    unsigned long long total_rows = batch * h_q * n;
    unsigned long long gqa = h_q / h_kv;
    unsigned int lane = threadIdx.x;
    float scale = __uint_as_float((unsigned int)scale_bits);

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long q_idx = row % n;
        unsigned long long bh_q = row / n;
        unsigned long long bi = bh_q / h_q;
        unsigned long long hi = bh_q % h_q;
        unsigned long long kv_hi = hi / gqa;
        unsigned long long bh_kv = bi * h_kv + kv_hi;

        unsigned long long t_q = q_idx / spatial_tokens;
        unsigned long long s_q = q_idx % spatial_tokens;
        unsigned long long t_end = (causal_temporal != 0ULL) ? (t_q + 1ULL) : frames;

        const float* q_row = q + row * head_dim;
        const float* k_head = k + bh_kv * n * head_dim;
        const float* v_head = v + bh_kv * n * head_dim;
        float* o_row = out + row * head_dim;

        bool has_any = false;
        float m_max = 0.0f;
        float l_sum = 0.0f;

        for (unsigned long long t_k = 0ULL; t_k < t_end; ++t_k) {
            unsigned long long dt = (t_q >= t_k) ? (t_q - t_k) : (t_k - t_q);
            unsigned int shift = 0U;
            unsigned long long tmp = dt + 1ULL;
            while (tmp > 1ULL) {
                tmp >>= 1ULL;
                shift += 1U;
            }
            unsigned long long shifted = (shift >= 64U) ? 0ULL : (base_band_width >> shift);
            unsigned long long band = (shifted > 0ULL) ? shifted : 1ULL;

            unsigned long long s_lo = (s_q > band) ? (s_q - band) : 0ULL;
            unsigned long long s_hi = s_q + band;
            if (s_hi >= spatial_tokens) {
                s_hi = spatial_tokens - 1ULL;
            }

            unsigned long long frame_base = t_k * spatial_tokens;
            for (unsigned long long s_k = s_lo; s_k <= s_hi; ++s_k) {
                unsigned long long k_idx = frame_base + s_k;
                const float* k_row = k_head + k_idx * head_dim;
                const float* v_row = v_head + k_idx * head_dim;

                float partial = 0.0f;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    partial += q_row[d] * k_row[d];
                }
                float dot = __shfl_sync(0xffffffffU, warp_reduce_sum(partial), 0);
                float score = dot * scale;

                if (!has_any) {
                    has_any = true;
                    m_max = score;
                    l_sum = 1.0f;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = v_row[d];
                    }
                } else if (score > m_max) {
                    float alpha = expf(m_max - score);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = score;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = o_row[d] * alpha + v_row[d];
                    }
                } else {
                    float p = expf(score - m_max);
                    l_sum += p;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] += p * v_row[d];
                    }
                }
            }
        }

        float inv_l = (has_any && l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
            o_row[d] = has_any ? (o_row[d] * inv_l) : 0.0f;
        }
    }
}

// 2A. Semantic K-Means Clustering & Densified KV Permutation per `(batch, head_kv)`.
//     1 warp (32 threads) per `(batch, head_kv)` head; deterministic strided init + Lloyd steps.
__global__ void synop_svg2_kmeans_cluster(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ centroids,
    float* __restrict__ centroids_next,
    int* __restrict__ counts,
    int* __restrict__ assign,
    int* __restrict__ cluster_offsets,
    int* __restrict__ perm,
    float* __restrict__ k_perm,
    float* __restrict__ v_perm,
    unsigned long long batch,
    unsigned long long h_kv,
    unsigned long long n,
    unsigned long long head_dim,
    unsigned long long num_clusters,
    unsigned long long kmeans_iters
) {
    unsigned long long total_heads = batch * h_kv;
    unsigned int lane = threadIdx.x;

    for (unsigned long long bh = (unsigned long long)blockIdx.x;
         bh < total_heads;
         bh += (unsigned long long)gridDim.x) {
        const float* k_head = k + bh * n * head_dim;
        const float* v_head = v + bh * n * head_dim;
        float* c_head = centroids + bh * num_clusters * head_dim;
        float* c_next = centroids_next + bh * num_clusters * head_dim;
        int* cnt_head = counts + bh * num_clusters;
        int* asg_head = assign + bh * n;
        int* off_head = cluster_offsets + bh * (num_clusters + 1ULL);
        int* perm_head = perm + bh * n;
        float* kp_head = k_perm + bh * n * head_dim;
        float* vp_head = v_perm + bh * n * head_dim;

        // Deterministic strided centroid initialization across 0..n
        for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
            unsigned long long init_idx = (c * n) / num_clusters;
            const float* src = k_head + init_idx * head_dim;
            float* dst = c_head + c * head_dim;
            for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                dst[d] = src[d];
            }
        }
        __syncwarp();

        // Lloyd iterations
        for (unsigned long long it = 0ULL; it < kmeans_iters; ++it) {
            for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                float* dst = c_next + c * head_dim;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    dst[d] = 0.0f;
                }
                if (lane == 0U) {
                    cnt_head[c] = 0;
                }
            }
            __syncwarp();

            for (unsigned long long i = 0ULL; i < n; ++i) {
                const float* ki = k_head + i * head_dim;
                unsigned long long best_c = 0ULL;
                float best_dist = 0.0f;
                for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                    const float* cc = c_head + c * head_dim;
                    float partial = 0.0f;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        float diff = ki[d] - cc[d];
                        partial += diff * diff;
                    }
                    float dist2 = __shfl_sync(0xffffffffU, warp_reduce_sum(partial), 0);
                    if (c == 0ULL || dist2 < best_dist) {
                        best_dist = dist2;
                        best_c = c;
                    }
                }
                float* acc_c = c_next + best_c * head_dim;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    acc_c[d] += ki[d];
                }
                if (lane == 0U) {
                    cnt_head[best_c] += 1;
                }
            }
            __syncwarp();

            for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                int cnt = cnt_head[c];
                if (cnt > 0) {
                    float inv_cnt = 1.0f / (float)cnt;
                    float* dst = c_head + c * head_dim;
                    const float* src = c_next + c * head_dim;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        dst[d] = src[d] * inv_cnt;
                    }
                }
            }
            __syncwarp();
        }

        // Final deterministic assignment pass & cluster counts
        if (lane == 0U) {
            for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                cnt_head[c] = 0;
            }
        }
        __syncwarp();

        for (unsigned long long i = 0ULL; i < n; ++i) {
            const float* ki = k_head + i * head_dim;
            unsigned long long best_c = 0ULL;
            float best_dist = 0.0f;
            for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                const float* cc = c_head + c * head_dim;
                float partial = 0.0f;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    float diff = ki[d] - cc[d];
                    partial += diff * diff;
                }
                float dist2 = __shfl_sync(0xffffffffU, warp_reduce_sum(partial), 0);
                if (c == 0ULL || dist2 < best_dist) {
                    best_dist = dist2;
                    best_c = c;
                }
            }
            if (lane == 0U) {
                asg_head[i] = (int)best_c;
                cnt_head[best_c] += 1;
            }
        }
        __syncwarp();

        // Prefix sum cluster offsets; reuse cnt_head as write cursor
        if (lane == 0U) {
            int acc = 0;
            for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                int cnt = cnt_head[c];
                off_head[c] = acc;
                cnt_head[c] = acc;
                acc += cnt;
            }
            off_head[num_clusters] = acc;
        }
        __syncwarp();

        // Scatter in ascending original token order so every cluster slice is sorted by token index
        for (unsigned long long i = 0ULL; i < n; ++i) {
            int c = asg_head[i];
            int pos = cnt_head[c];
            __syncwarp();
            if (lane == 0U) {
                cnt_head[c] = pos + 1;
                perm_head[pos] = (int)i;
            }
            const float* ks = k_head + i * head_dim;
            const float* vs = v_head + i * head_dim;
            float* kd = kp_head + (unsigned long long)pos * head_dim;
            float* vd = vp_head + (unsigned long long)pos * head_dim;
            for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                kd[d] = ks[d];
                vd[d] = vs[d];
            }
            __syncwarp();
        }
    }
}

// 2B. Semantic Block-Sparse Attention over Densified Permuted KV Clusters + Scatter-Back.
//     1 warp (32 threads) per `(batch, head_q, q_pos)` via grid-stride loop.
__global__ void synop_svg2_block_sparse_attn(
    const float* __restrict__ q,
    const float* __restrict__ k_perm,
    const float* __restrict__ v_perm,
    const float* __restrict__ centroids,
    const int* __restrict__ perm,
    const int* __restrict__ cluster_offsets,
    const int* __restrict__ assign,
    float* __restrict__ c_scores,
    unsigned char* __restrict__ sel_mask,
    float* __restrict__ out,
    unsigned int* __restrict__ active_counts,
    unsigned long long batch,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long n,
    unsigned long long head_dim,
    unsigned long long num_clusters,
    unsigned long long top_k_clusters,
    unsigned long long causal,
    unsigned long long scale_bits
) {
    unsigned long long total_rows = batch * h_q * n;
    unsigned long long gqa = h_q / h_kv;
    unsigned int lane = threadIdx.x;
    float scale = __uint_as_float((unsigned int)scale_bits);

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long q_pos = row % n;
        unsigned long long bh_q = row / n;
        unsigned long long bi = bh_q / h_q;
        unsigned long long hi = bh_q % h_q;
        unsigned long long kv_hi = hi / gqa;
        unsigned long long bh_kv = bi * h_kv + kv_hi;

        const int* perm_head = perm + bh_kv * n;
        const int* off_head = cluster_offsets + bh_kv * (num_clusters + 1ULL);
        const int* asg_head = assign + bh_kv * n;
        const float* c_head = centroids + bh_kv * num_clusters * head_dim;
        const float* kp_head = k_perm + bh_kv * n * head_dim;
        const float* vp_head = v_perm + bh_kv * n * head_dim;

        unsigned long long q_orig = (unsigned long long)perm_head[q_pos];
        const float* q_row = q + (bh_q * n + q_orig) * head_dim;
        float* o_row = out + (bh_q * n + q_orig) * head_dim;
        float* cs_row = c_scores + row * num_clusters;
        unsigned char* sm_row = sel_mask + row * num_clusters;

        // Score query against all eligible non-empty cluster centroids
        for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
            int start = off_head[c];
            int end = off_head[c + 1ULL];
            bool eligible = (end > start)
                && (causal == 0ULL || (unsigned long long)perm_head[start] <= q_orig);
            if (eligible) {
                const float* cc = c_head + c * head_dim;
                float partial = 0.0f;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    partial += q_row[d] * cc[d];
                }
                float score = __shfl_sync(0xffffffffU, warp_reduce_sum(partial), 0) * scale;
                if (lane == 0U) {
                    cs_row[c] = score;
                    sm_row[c] = 0U;
                }
            } else if (lane == 0U) {
                cs_row[c] = 0.0f;
                sm_row[c] = 2U;
            }
        }
        __syncwarp();

        // Select top_k_clusters deterministically (smaller cluster id wins ties) + force self-cluster
        if (lane == 0U) {
            for (unsigned long long step = 0ULL; step < top_k_clusters; ++step) {
                bool found = false;
                unsigned long long best_c = 0ULL;
                float best_s = 0.0f;
                for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
                    if (sm_row[c] == 0U) {
                        float s = cs_row[c];
                        if (!found || s > best_s) {
                            found = true;
                            best_s = s;
                            best_c = c;
                        }
                    }
                }
                if (!found) {
                    break;
                }
                sm_row[best_c] = 1U;
            }
            int self_c = asg_head[q_orig];
            sm_row[self_c] = 1U;
        }
        __syncwarp();

        // Attend over selected densified clusters and scatter output to original token index q_orig
        bool has_any = false;
        float m_max = 0.0f;
        float l_sum = 0.0f;
        unsigned int active_cnt = 0U;

        for (unsigned long long c = 0ULL; c < num_clusters; ++c) {
            if (sm_row[c] != 1U) {
                continue;
            }
            int start = off_head[c];
            int end = off_head[c + 1ULL];
            for (int pos = start; pos < end; ++pos) {
                unsigned long long k_orig = (unsigned long long)perm_head[pos];
                if (causal != 0ULL && k_orig > q_orig) {
                    break;
                }
                const float* k_row = kp_head + (unsigned long long)pos * head_dim;
                const float* v_row = vp_head + (unsigned long long)pos * head_dim;

                float partial = 0.0f;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    partial += q_row[d] * k_row[d];
                }
                float score = __shfl_sync(0xffffffffU, warp_reduce_sum(partial), 0) * scale;
                active_cnt += 1U;

                if (!has_any) {
                    has_any = true;
                    m_max = score;
                    l_sum = 1.0f;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = v_row[d];
                    }
                } else if (score > m_max) {
                    float alpha = expf(m_max - score);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = score;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = o_row[d] * alpha + v_row[d];
                    }
                } else {
                    float p = expf(score - m_max);
                    l_sum += p;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] += p * v_row[d];
                    }
                }
            }
        }

        float inv_l = (has_any && l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
            o_row[d] = has_any ? (o_row[d] * inv_l) : 0.0f;
        }
        if (lane == 0U) {
            active_counts[row] = active_cnt;
        }
    }
}

// 3A. Outlier-Smoothed Quantized Attention: Channel-wise Key Mean in FP64.
__global__ void synop_sage_k_mean(
    const float* __restrict__ k,
    float* __restrict__ k_mean,
    unsigned long long batch,
    unsigned long long h_kv,
    unsigned long long n,
    unsigned long long head_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * h_kv * head_dim;
    if (idx >= total) return;

    unsigned long long d = idx % head_dim;
    unsigned long long bh = idx / head_dim;
    const float* k_head = k + bh * n * head_dim;

    double acc = 0.0;
    for (unsigned long long t = 0ULL; t < n; ++t) {
        acc += (double)k_head[t * head_dim + d];
    }
    k_mean[idx] = (float)(acc / (double)n);
}

// 3B. Outlier-Smoothed Quantized Attention: Per-Block Symmetric INT8 Quantization ([-127, 127]).
//     1 warp (32 threads) per `(batch, head, block)` via grid-stride loop.
__global__ void synop_sage_quant_blocks(
    const float* __restrict__ src,
    const float* __restrict__ channel_mean,
    signed char* __restrict__ dst_i8,
    float* __restrict__ scales,
    unsigned long long batch,
    unsigned long long n_heads,
    unsigned long long n,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_blocks,
    unsigned long long subtract_mean
) {
    unsigned long long total_blocks = batch * n_heads * num_blocks;
    unsigned int lane = threadIdx.x;

    for (unsigned long long b_idx = (unsigned long long)blockIdx.x;
         b_idx < total_blocks;
         b_idx += (unsigned long long)gridDim.x) {
        unsigned long long blk = b_idx % num_blocks;
        unsigned long long bh = b_idx / num_blocks;
        unsigned long long t_start = blk * block_size;
        unsigned long long t_end = t_start + block_size;
        if (t_end > n) {
            t_end = n;
        }

        const float* src_head = src + bh * n * head_dim;
        const float* mean_head = channel_mean + bh * head_dim;
        signed char* dst_head = dst_i8 + bh * n * head_dim;

        float local_amax = 0.0f;
        for (unsigned long long t = t_start; t < t_end; ++t) {
            const float* row = src_head + t * head_dim;
            for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                float val = row[d];
                if (subtract_mean != 0ULL) {
                    val = (float)((double)val - (double)mean_head[d]);
                }
                local_amax = fmaxf(local_amax, fabsf(val));
            }
        }
        float amax = __shfl_sync(0xffffffffU, warp_reduce_max(local_amax), 0);
        float sc = fmaxf(amax / 127.0f, 1e-8f);
        if (lane == 0U) {
            scales[b_idx] = sc;
        }
        float inv_sc = 1.0f / sc;

        for (unsigned long long t = t_start; t < t_end; ++t) {
            const float* row = src_head + t * head_dim;
            signed char* dst_row = dst_head + t * head_dim;
            for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                float val = row[d];
                if (subtract_mean != 0ULL) {
                    val = (float)((double)val - (double)mean_head[d]);
                }
                float qf = fminf(fmaxf(roundf(val * inv_sc), -127.0f), 127.0f);
                dst_row[d] = (signed char)((int)qf);
            }
        }
    }
}

// 3C. Fused Outlier-Smoothed Per-Block INT8 Dot-Product Attention + Online Softmax + FP32 V Aggregation.
//     1 warp (32 threads) per `(batch, head_q, qi)` row via grid-stride loop.
__global__ void synop_sage_smooth_quant_attn(
    const signed char* __restrict__ q_i8,
    const signed char* __restrict__ k_i8,
    const float* __restrict__ v,
    const float* __restrict__ q_scales,
    const float* __restrict__ k_scales,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long n,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long num_blocks,
    unsigned long long causal,
    unsigned long long inv_sqrt_d_bits
) {
    unsigned long long total_rows = batch * h_q * n;
    unsigned long long gqa = h_q / h_kv;
    unsigned int lane = threadIdx.x;
    float inv_sqrt_d = __uint_as_float((unsigned int)inv_sqrt_d_bits);

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < total_rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long qi = row % n;
        unsigned long long bh_q = row / n;
        unsigned long long bi = bh_q / h_q;
        unsigned long long hi = bh_q % h_q;
        unsigned long long kv_hi = hi / gqa;
        unsigned long long bh_kv = bi * h_kv + kv_hi;

        unsigned long long q_blk = qi / block_size;
        float s_q = q_scales[bh_q * num_blocks + q_blk];
        unsigned long long k_limit = (causal != 0ULL) ? (qi + 1ULL) : n;
        unsigned long long k_blk_end = (k_limit + block_size - 1ULL) / block_size;

        const signed char* q_row = q_i8 + row * head_dim;
        const signed char* k_head = k_i8 + bh_kv * n * head_dim;
        const float* v_head = v + bh_kv * n * head_dim;
        const float* ks_head = k_scales + bh_kv * num_blocks;
        float* o_row = out + row * head_dim;

        bool has_any = false;
        float m_max = 0.0f;
        float l_sum = 0.0f;

        for (unsigned long long k_blk = 0ULL; k_blk < k_blk_end; ++k_blk) {
            float qk_scale = s_q * ks_head[k_blk] * inv_sqrt_d;
            unsigned long long t_start = k_blk * block_size;
            unsigned long long t_end = t_start + block_size;
            if (t_end > k_limit) {
                t_end = k_limit;
            }
            for (unsigned long long ki = t_start; ki < t_end; ++ki) {
                const signed char* k_row = k_head + ki * head_dim;
                const float* v_row = v_head + ki * head_dim;

                int local_dot = 0;
                for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                    local_dot += (int)q_row[d] * (int)k_row[d];
                }
                local_dot += __shfl_down_sync(0xffffffffU, local_dot, 16);
                local_dot += __shfl_down_sync(0xffffffffU, local_dot, 8);
                local_dot += __shfl_down_sync(0xffffffffU, local_dot, 4);
                local_dot += __shfl_down_sync(0xffffffffU, local_dot, 2);
                local_dot += __shfl_down_sync(0xffffffffU, local_dot, 1);
                int total_dot = __shfl_sync(0xffffffffU, local_dot, 0);
                float score = (float)total_dot * qk_scale;

                if (!has_any) {
                    has_any = true;
                    m_max = score;
                    l_sum = 1.0f;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = v_row[d];
                    }
                } else if (score > m_max) {
                    float alpha = expf(m_max - score);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = score;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] = o_row[d] * alpha + v_row[d];
                    }
                } else {
                    float p = expf(score - m_max);
                    l_sum += p;
                    for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
                        o_row[d] += p * v_row[d];
                    }
                }
            }
        }

        float inv_l = (has_any && l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (unsigned long long d = (unsigned long long)lane; d < head_dim; d += 32ULL) {
            o_row[d] = has_any ? (o_row[d] * inv_l) : 0.0f;
        }
    }
}

// 4A. Orthonormal Type-II DCT along Horizon axis H for `[B, H, A]` + quantized I32 bin output.
__global__ void synop_fast_dct_ii(
    const float* __restrict__ actions,
    int* __restrict__ tokens_i32,
    float* __restrict__ coeffs_f32,
    unsigned long long batch,
    unsigned long long horizon,
    unsigned long long action_dim,
    unsigned long long scale_bits
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * horizon * action_dim;
    if (idx >= total) return;

    unsigned long long a = idx % action_dim;
    unsigned long long bk = idx / action_dim;
    unsigned long long k = bk % horizon;
    unsigned long long b = bk / horizon;

    const double pi = 3.14159265358979323846;
    double h_f = (double)horizon;
    double alpha = (k == 0ULL) ? (1.0 / sqrt(h_f)) : sqrt(2.0 / h_f);
    double freq = pi * (double)k / h_f;

    const float* batch_base = actions + b * horizon * action_dim;
    double acc = 0.0;
    for (unsigned long long n = 0ULL; n < horizon; ++n) {
        double x = (double)batch_base[n * action_dim + a];
        acc += x * cos(freq * ((double)n + 0.5));
    }
    double coeff = alpha * acc;
    float coeff_f = (float)coeff;
    coeffs_f32[idx] = coeff_f;

    double scale = (double)__uint_as_float((unsigned int)scale_bits);
    double scaled = round((double)coeff_f * scale);
    if (scaled < -2147483648.0) {
        scaled = -2147483648.0;
    } else if (scaled > 2147483647.0) {
        scaled = 2147483647.0;
    }
    tokens_i32[idx] = (int)scaled;
}

// 4B. Dequantization + Orthonormal Type-III IDCT along Horizon axis H for `[B, H, A]` (I32 or F32 input).
__global__ void synop_fast_idct_iii(
    const unsigned char* __restrict__ tokens_raw,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long horizon,
    unsigned long long action_dim,
    unsigned long long scale_bits,
    unsigned long long is_i32
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * horizon * action_dim;
    if (idx >= total) return;

    unsigned long long a = idx % action_dim;
    unsigned long long bn = idx / action_dim;
    unsigned long long n = bn % horizon;
    unsigned long long b = bn / horizon;

    const double pi = 3.14159265358979323846;
    double h_f = (double)horizon;
    double inv_scale = 1.0 / (double)__uint_as_float((unsigned int)scale_bits);
    double alpha0 = 1.0 / sqrt(h_f);
    double alpha_k = sqrt(2.0 / h_f);
    double angle_step = pi * ((double)n + 0.5) / h_f;

    const int* tok_i32 = (const int*)tokens_raw;
    const float* tok_f32 = (const float*)tokens_raw;
    unsigned long long batch_off = b * horizon * action_dim;

    double acc = 0.0;
    for (unsigned long long k = 0ULL; k < horizon; ++k) {
        unsigned long long src_idx = batch_off + k * action_dim + a;
        double raw = (is_i32 != 0ULL) ? (double)tok_i32[src_idx] : (double)tok_f32[src_idx];
        double c = raw * inv_scale;
        double alpha = (k == 0ULL) ? alpha0 : alpha_k;
        acc += alpha * c * cos(angle_step * (double)k);
    }
    out[idx] = (float)acc;
}

} // extern "C"
