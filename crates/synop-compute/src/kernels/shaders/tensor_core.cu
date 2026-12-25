extern "C" {

__global__ void synop_tc_bcast_fwd(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const unsigned int* __restrict__ meta, // [0..8]=out_shape, [8..16]=a_strides, [16..24]=b_strides
    float* __restrict__ out,
    unsigned long long numel,
    unsigned long long rank,
    unsigned long long op
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long ia = 0, ib = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        ia += c * (unsigned long long)meta[8 + d];
        ib += c * (unsigned long long)meta[16 + d];
    }
    float av = a[ia], bv = b[ib];
    float r = 0.0f;
    if (op == 0) r = av + bv;
    else if (op == 1) r = av - bv;
    else if (op == 2) r = av * bv;
    else if (op == 3) r = av / bv;
    else if (op == 4) r = (av > bv) ? av : bv;
    else r = (av < bv) ? av : bv;
    out[idx] = r;
}

__global__ void synop_tc_bcast_bwd_full(
    const float* __restrict__ dy,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const unsigned int* __restrict__ meta,
    float* __restrict__ da,
    float* __restrict__ db,
    unsigned long long numel,
    unsigned long long rank,
    unsigned long long op
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long ia = 0, ib = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        ia += c * (unsigned long long)meta[8 + d];
        ib += c * (unsigned long long)meta[16 + d];
    }
    float g = dy[idx], av = a[ia], bv = b[ib];
    float ga = 0.0f, gb = 0.0f;
    if (op == 0) { ga = g; gb = g; }
    else if (op == 1) { ga = g; gb = -g; }
    else if (op == 2) { ga = g * bv; gb = g * av; }
    else if (op == 3) { ga = g / bv; gb = -g * av / (bv * bv); }
    else if (op == 4) {
        if (av > bv) { ga = g; gb = 0.0f; }
        else if (bv > av) { ga = 0.0f; gb = g; }
        else { ga = 0.5f * g; gb = 0.5f * g; }
    } else {
        if (av < bv) { ga = g; gb = 0.0f; }
        else if (bv < av) { ga = 0.0f; gb = g; }
        else { ga = 0.5f * g; gb = 0.5f * g; }
    }
    da[idx] = ga;
    db[idx] = gb;
}

__global__ void synop_tc_cmp_bcast(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const unsigned int* __restrict__ meta,
    float* __restrict__ out,
    unsigned long long numel,
    unsigned long long rank,
    unsigned long long op
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long ia = 0, ib = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        ia += c * (unsigned long long)meta[8 + d];
        ib += c * (unsigned long long)meta[16 + d];
    }
    float av = a[ia], bv = b[ib];
    int c = 0;
    if (op == 0) c = (av == bv);
    else if (op == 1) c = (av != bv);
    else if (op == 2) c = (av < bv);
    else if (op == 3) c = (av <= bv);
    else if (op == 4) c = (av > bv);
    else c = (av >= bv);
    out[idx] = c ? 1.0f : 0.0f;
}

__device__ __forceinline__ float synop_safe_powf(float v, float p) {
    if (p == 0.0f) return 1.0f;
    if (p == 1.0f) return v;
    if (p == 2.0f) return v * v;
    if (p == 3.0f) return v * v * v;
    if (p == -1.0f) return 1.0f / v;
    if (p == 0.5f) return sqrtf(v);
    if (p == -0.5f) return rsqrtf(v);
    if (v > 0.0f) return powf(v, p);
    if (v == 0.0f) return (p > 0.0f) ? 0.0f : (1.0f / 0.0f);
    float ip = rintf(p);
    if (ip == p) {
        int n = (int)ip;
        float mag = powf(-v, p);
        return (n & 1) ? -mag : mag;
    }
    return nanf("");
}

__global__ void synop_tc_unary_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long numel,
    unsigned long long op,
    unsigned long long p1_bits,
    unsigned long long p2_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    float v = x[i];
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    float r = v;
    if (op == 0) r = expf(v);
    else if (op == 1) r = logf(v);
    else if (op == 2) r = sqrtf(v);
    else if (op == 3) r = rsqrtf(v);
    else if (op == 4) r = fabsf(v);
    else if (op == 5) r = -v;
    else if (op == 6) r = sinf(v);
    else if (op == 7) r = cosf(v);
    else if (op == 8) r = synop_safe_powf(v, p1);
    else r = fminf(fmaxf(v, p1), p2);
    out[i] = r;
}

__global__ void synop_tc_unary_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dx,
    unsigned long long numel,
    unsigned long long op,
    unsigned long long p1_bits,
    unsigned long long p2_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    float g = dy[i], v = x[i];
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    float r = 0.0f;
    if (op == 0) r = g * expf(v);
    else if (op == 1) r = g / v;
    else if (op == 2) r = g / (2.0f * sqrtf(v));
    else if (op == 3) r = -0.5f * g / (v * sqrtf(v));
    else if (op == 4) r = (v > 0.0f) ? g : ((v < 0.0f) ? -g : 0.0f);
    else if (op == 5) r = -g;
    else if (op == 6) r = g * cosf(v);
    else if (op == 7) r = -g * sinf(v);
    else if (op == 8) r = g * p1 * synop_safe_powf(v, p1 - 1.0f);
    else r = (v >= p1 && v <= p2) ? g : 0.0f;
    dx[i] = r;
}

__global__ void synop_tc_where_fwd(
    const float* __restrict__ mask,
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (mask[i] != 0.0f) ? x[i] : y[i];
}

__global__ void synop_tc_where_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ mask,
    float* __restrict__ dx,
    float* __restrict__ dy_in,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (mask[i] != 0.0f) { dx[i] = dy[i]; dy_in[i] = 0.0f; }
        else { dx[i] = 0.0f; dy_in[i] = dy[i]; }
    }
}

__global__ void synop_tc_masked_fill(
    const float* __restrict__ x,
    const float* __restrict__ mask,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long val_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float val = __uint_as_float((unsigned int)val_bits);
        out[i] = (mask[i] != 0.0f) ? val : x[i];
    }
}

__global__ void synop_tc_tril_triu(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long batches,
    unsigned long long rows,
    unsigned long long cols,
    long long diag,
    unsigned long long upper
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batches * rows * cols;
    if (idx >= total) return;
    unsigned long long rem = idx % (rows * cols);
    long long r = (long long)(rem / cols);
    long long c = (long long)(rem % cols);
    long long diff = c - r;
    int keep = upper ? (diff >= diag) : (diff <= diag);
    out[idx] = keep ? x[idx] : 0.0f;
}

__global__ void synop_tc_reduce_sum_mean(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long is_mean
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float acc = 0.0f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        acc += x[(o * dim_size + d) * inner + i];
    }
    out[oi] = is_mean ? (acc / (float)dim_size) : acc;
}

__global__ void synop_tc_reduce_sum_mean_bwd(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long is_mean
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * dim_size * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long o = idx / (dim_size * inner);
    float scale = is_mean ? (1.0f / (float)dim_size) : 1.0f;
    dx[idx] = dy[o * inner + i] * scale;
}

__global__ void synop_tc_reduce_max_min(
    const float* __restrict__ x,
    float* __restrict__ vals,
    unsigned int* __restrict__ indices,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long is_max
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float best_v = x[(o * dim_size) * inner + i];
    unsigned int best_d = 0;
    for (unsigned long long d = 1; d < dim_size; ++d) {
        float v = x[(o * dim_size + d) * inner + i];
        int better = is_max ? (v > best_v) : (v < best_v);
        if (better) { best_v = v; best_d = (unsigned int)d; }
    }
    vals[oi] = best_v;
    indices[oi] = best_d;
}

__global__ void synop_tc_reduce_max_min_bwd(
    const float* __restrict__ dy,
    const unsigned int* __restrict__ indices,
    float* __restrict__ dx,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    unsigned long long d = (unsigned long long)indices[oi];
    dx[(o * dim_size + d) * inner + i] = dy[oi];
}

__global__ void synop_tc_var_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long unbiased
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float mean = 0.0f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        mean += x[(o * dim_size + d) * inner + i];
    }
    mean /= (float)dim_size;
    float sq = 0.0f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        float diff = x[(o * dim_size + d) * inner + i] - mean;
        sq = fmaf(diff, diff, sq);
    }
    float denom = (unbiased && dim_size > 1) ? (float)(dim_size - 1) : (float)dim_size;
    out[oi] = sq / denom;
}

__global__ void synop_tc_var_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dx,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long unbiased
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float mean = 0.0f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        mean += x[(o * dim_size + d) * inner + i];
    }
    mean /= (float)dim_size;
    float denom = (unbiased && dim_size > 1) ? (float)(dim_size - 1) : (float)dim_size;
    float g = dy[oi] * (2.0f / denom);
    for (unsigned long long d = 0; d < dim_size; ++d) {
        unsigned long long idx = (o * dim_size + d) * inner + i;
        dx[idx] = g * (x[idx] - mean);
    }
}

__global__ void synop_tc_lse_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float mx = -3.402823466e+38f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        float v = x[(o * dim_size + d) * inner + i];
        if (v > mx) mx = v;
    }
    float se = 0.0f;
    for (unsigned long long d = 0; d < dim_size; ++d) {
        se += expf(x[(o * dim_size + d) * inner + i] - mx);
    }
    out[oi] = mx + logf(se);
}

__global__ void synop_tc_lse_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ lse,
    float* __restrict__ dx,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * dim_size * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long o = idx / (dim_size * inner);
    unsigned long long oi = o * inner + i;
    dx[idx] = dy[oi] * expf(x[idx] - lse[oi]);
}

__global__ void synop_tc_cumsum(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long reverse
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    float acc = 0.0f;
    if (!reverse) {
        for (unsigned long long d = 0; d < dim_size; ++d) {
            unsigned long long idx = (o * dim_size + d) * inner + i;
            acc += x[idx];
            out[idx] = acc;
        }
    } else {
        for (long long d = (long long)dim_size - 1; d >= 0; --d) {
            unsigned long long idx = (o * dim_size + (unsigned long long)d) * inner + i;
            acc += x[idx];
            out[idx] = acc;
        }
    }
}

// Fast block-parallel SMEM warp-reduce Top-K for inner==1, dim_size<=4096, k<=128 (1 block = 128 threads / row).
__global__ void synop_tc_topk_block_smem(
    const float* __restrict__ x,
    float* __restrict__ vals,
    unsigned int* __restrict__ indices,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long k,
    unsigned long long largest
) {
    unsigned long long o = (unsigned long long)blockIdx.x;
    if (o >= outer) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    unsigned int n = (unsigned int)dim_size;
    float sentinel = largest ? -3.402823466e+38f : 3.402823466e+38f;

    extern __shared__ float sm_row[];
    __shared__ float sm_val[4];
    __shared__ unsigned int sm_idx[4];

    const float* x_row = x + o * dim_size;
    for (unsigned int d = (unsigned int)tid; d < n; d += 128U) {
        sm_row[d] = x_row[d];
    }
    __syncthreads();

    float* v_out = vals + o * k;
    unsigned int* i_out = indices + o * k;

    for (unsigned long long j = 0; j < k; ++j) {
        float best_v = sentinel;
        unsigned int best_d = 0xFFFFFFFFU;
        for (unsigned int d = (unsigned int)tid; d < n; d += 128U) {
            float v = sm_row[d];
            bool better = largest ? (v > best_v || (v == best_v && d < best_d))
                                  : (v < best_v || (v == best_v && d < best_d));
            if (better) {
                best_v = v;
                best_d = d;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFU, best_v, off);
            unsigned int od = __shfl_down_sync(0xFFFFFFFFU, best_d, off);
            bool better = largest ? (ov > best_v || (ov == best_v && od < best_d))
                                  : (ov < best_v || (ov == best_v && od < best_d));
            if (better) {
                best_v = ov;
                best_d = od;
            }
        }
        if (lane == 0) {
            sm_val[warp] = best_v;
            sm_idx[warp] = best_d;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_val[0];
            unsigned int fd = sm_idx[0];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                float ov = sm_val[w];
                unsigned int od = sm_idx[w];
                bool better = largest ? (ov > fv || (ov == fv && od < fd))
                                      : (ov < fv || (ov == fv && od < fd));
                if (better) {
                    fv = ov;
                    fd = od;
                }
            }
            v_out[j] = fv;
            i_out[j] = fd;
            if (fd < n) {
                sm_row[fd] = sentinel;
            }
        }
        __syncthreads();
    }
}

__global__ void synop_tc_topk(
    const float* __restrict__ x,
    float* __restrict__ vals,
    unsigned int* __restrict__ indices,
    unsigned long long outer,
    unsigned long long dim_size,
    unsigned long long inner,
    unsigned long long k,
    unsigned long long largest
) {
    unsigned long long oi = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= outer * inner) return;
    unsigned long long o = oi / inner;
    unsigned long long i = oi % inner;
    // Simple deterministic selection of top-k entries per lane (exact tie-breaking by smaller index).
    for (unsigned long long j = 0; j < k; ++j) {
        float best_v = largest ? -3.402823466e+38f : 3.402823466e+38f;
        unsigned int best_d = 0;
        for (unsigned long long d = 0; d < dim_size; ++d) {
            int already = 0;
            for (unsigned long long p = 0; p < j; ++p) {
                if (indices[(o * k + p) * inner + i] == (unsigned int)d) { already = 1; break; }
            }
            if (already) continue;
            float v = x[(o * dim_size + d) * inner + i];
            int better = largest ? (v > best_v) : (v < best_v);
            if (better) { best_v = v; best_d = (unsigned int)d; }
        }
        vals[(o * k + j) * inner + i] = best_v;
        indices[(o * k + j) * inner + i] = best_d;
    }
}

__global__ void synop_tc_permute_nd(
    const float* __restrict__ x,
    const unsigned int* __restrict__ meta, // [0..8]=out_shape, [8..16]=mapped_in_strides
    float* __restrict__ out,
    unsigned long long numel,
    unsigned long long rank
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long src = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        src += c * (unsigned long long)meta[8 + d];
    }
    out[idx] = x[src];
}

__global__ void synop_tc_permute_nd_u16(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ meta,
    unsigned short* __restrict__ out,
    unsigned long long numel,
    unsigned long long rank
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long src = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        src += c * (unsigned long long)meta[8 + d];
    }
    out[idx] = x[src];
}

__global__ void synop_tc_permute_nd_u8(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ meta,
    unsigned char* __restrict__ out,
    unsigned long long numel,
    unsigned long long rank
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    unsigned long long rem = idx;
    unsigned long long src = 0;
    for (int d = (int)rank - 1; d >= 0; --d) {
        unsigned long long dim = meta[d];
        unsigned long long c = rem % dim;
        rem /= dim;
        src += c * (unsigned long long)meta[8 + d];
    }
    out[idx] = x[src];
}

// Single-launch 128-bit vectorized float4 cat for 2 contiguous tensors (outer == 1, dim == 0).
__global__ void synop_tc_cat2_contig_f4(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ out,
    unsigned long long n4_a,
    unsigned long long n4_total
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4_total) return;
    out[idx] = (idx < n4_a) ? a[idx] : b[idx - n4_a];
}

__global__ void synop_tc_cat_copy(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long outer,
    unsigned long long src_dim,
    unsigned long long dst_dim,
    unsigned long long dst_offset,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * src_dim * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long d = (idx / inner) % src_dim;
    unsigned long long o = idx / (src_dim * inner);
    dst[(o * dst_dim + dst_offset + d) * inner + i] = src[idx];
}

__global__ void synop_tc_slice_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long in_dim,
    unsigned long long len,
    unsigned long long start,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * len * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long d = (idx / inner) % len;
    unsigned long long o = idx / (len * inner);
    out[idx] = x[(o * in_dim + start + d) * inner + i];
}

__global__ void synop_tc_slice_fwd_u16(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    unsigned long long outer,
    unsigned long long in_dim,
    unsigned long long len,
    unsigned long long start,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * len * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long d = (idx / inner) % len;
    unsigned long long o = idx / (len * inner);
    out[idx] = x[(o * in_dim + start + d) * inner + i];
}

__global__ void synop_tc_slice_fwd_u8(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long in_dim,
    unsigned long long len,
    unsigned long long start,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * len * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long d = (idx / inner) % len;
    unsigned long long o = idx / (len * inner);
    out[idx] = x[(o * in_dim + start + d) * inner + i];
}

__global__ void synop_tc_gather(
    const float* __restrict__ x,
    const unsigned int* __restrict__ indices,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long idx_dim,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * idx_dim * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long o = idx / (idx_dim * inner);
    unsigned long long g = (unsigned long long)indices[idx];
    out[idx] = x[(o * x_dim + g) * inner + i];
}

__global__ void synop_tc_scatter_add(
    const float* __restrict__ src,
    const unsigned int* __restrict__ indices,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long out_dim,
    unsigned long long idx_dim,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * idx_dim * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long o = idx / (idx_dim * inner);
    unsigned long long dst_d = (unsigned long long)indices[idx];
    atomicAdd(&out[(o * out_dim + dst_d) * inner + i], src[idx]);
}

__global__ void synop_tc_index_select(
    const float* __restrict__ x,
    const unsigned int* __restrict__ indices,
    float* __restrict__ out,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long n_idx,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * n_idx * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long j = (idx / inner) % n_idx;
    unsigned long long o = idx / (n_idx * inner);
    unsigned long long src_d = (unsigned long long)indices[j];
    out[idx] = x[(o * x_dim + src_d) * inner + i];
}

__global__ void synop_tc_index_select_u16(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ indices,
    unsigned short* __restrict__ out,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long n_idx,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * n_idx * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long j = (idx / inner) % n_idx;
    unsigned long long o = idx / (n_idx * inner);
    unsigned long long src_d = (unsigned long long)indices[j];
    out[idx] = x[(o * x_dim + src_d) * inner + i];
}

__global__ void synop_tc_index_select_u64(
    const unsigned long long* __restrict__ x,
    const unsigned int* __restrict__ indices,
    unsigned long long* __restrict__ out,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long n_idx,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * n_idx * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long j = (idx / inner) % n_idx;
    unsigned long long o = idx / (n_idx * inner);
    unsigned long long src_d = (unsigned long long)indices[j];
    out[idx] = x[(o * x_dim + src_d) * inner + i];
}

__global__ void synop_tc_index_select_u8(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long n_idx,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * n_idx * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long j = (idx / inner) % n_idx;
    unsigned long long o = idx / (n_idx * inner);
    unsigned long long src_d = (unsigned long long)indices[j];
    out[idx] = x[(o * x_dim + src_d) * inner + i];
}

__global__ void synop_tc_index_select_bwd(
    const float* __restrict__ dy,
    const unsigned int* __restrict__ indices,
    float* __restrict__ dx,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long n_idx,
    unsigned long long inner
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * n_idx * inner) return;
    unsigned long long i = idx % inner;
    unsigned long long j = (idx / inner) % n_idx;
    unsigned long long o = idx / (n_idx * inner);
    unsigned long long dst_d = (unsigned long long)indices[j];
    atomicAdd(&dx[(o * x_dim + dst_d) * inner + i], dy[idx]);
}

// Fast 16B-vectorized Bool/U8-mask where_select for F32 (4 elements/thread)
__global__ void synop_tc_where_bool_f32_vec4(
    const uchar4* __restrict__ mask,
    const float4* __restrict__ x,
    const float4* __restrict__ y,
    float4* __restrict__ out,
    unsigned long long n4
) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n4) {
        uchar4 m = mask[i];
        float4 xv = x[i];
        float4 yv = y[i];
        out[i] = make_float4(
            m.x ? xv.x : yv.x,
            m.y ? xv.y : yv.y,
            m.z ? xv.z : yv.z,
            m.w ? xv.w : yv.w
        );
    }
}

__global__ void synop_tc_where_bool_f32_scalar(
    const unsigned char* __restrict__ mask,
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < n) out[i] = mask[i] ? x[i] : y[i];
}

} // extern "C"
