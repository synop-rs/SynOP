extern "C" {

__global__ void synop_opt_sgd(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ vel,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long mom_b,
    unsigned long long damp_b, unsigned long long wd_b,
    unsigned long long nesterov, unsigned long long step
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float mom = __uint_as_float((unsigned int)mom_b);
    float damp = __uint_as_float((unsigned int)damp_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float d = gv;
    if (mom != 0.0f) {
        float v = (step <= 1ULL) ? gv : (mom * vel[i] + (1.0f - damp) * gv);
        vel[i] = v;
        d = nesterov ? (gv + mom * v) : v;
    }
    p[i] -= lr * d;
}

__global__ void synop_opt_adam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float* __restrict__ vmax,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long bc1_b, unsigned long long bc2_b,
    unsigned long long decoupled, unsigned long long amsgrad
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float bc1 = __uint_as_float((unsigned int)bc1_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float pv = p[i];
    float gv = g[i];
    if (decoupled) pv *= (1.0f - lr * wd);
    else if (wd != 0.0f) gv += wd * pv;
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float ve = vi;
    if (amsgrad) {
        ve = fmaxf(vmax[i], vi);
        vmax[i] = ve;
    }
    p[i] = pv - lr * (mi / bc1) / (sqrtf(ve / bc2) + eps);
}

__global__ void synop_opt_rmsprop(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ v,
    float* __restrict__ buf,
    float* __restrict__ gavg,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long alpha_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long mom_b, unsigned long long centered
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float alpha = __uint_as_float((unsigned int)alpha_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float mom = __uint_as_float((unsigned int)mom_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float vi = alpha * v[i] + (1.0f - alpha) * gv * gv;
    v[i] = vi;
    float denom;
    if (centered) {
        float ga = alpha * gavg[i] + (1.0f - alpha) * gv;
        gavg[i] = ga;
        denom = sqrtf(fmaxf(vi - ga * ga, 0.0f)) + eps;
    } else {
        denom = sqrtf(vi) + eps;
    }
    if (mom > 0.0f) {
        float bi = mom * buf[i] + gv / denom;
        buf[i] = bi;
        p[i] -= lr * bi;
    } else {
        p[i] -= lr * (gv / denom);
    }
}

__global__ void synop_opt_adagrad(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ sum_sq,
    unsigned long long n,
    unsigned long long clr_b, unsigned long long wd_b, unsigned long long eps_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float clr = __uint_as_float((unsigned int)clr_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float ss = sum_sq[i] + gv * gv;
    sum_sq[i] = ss;
    p[i] -= clr * gv / (sqrtf(ss) + eps);
}

__global__ void synop_opt_adadelta(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ sq_avg,
    float* __restrict__ acc_delta,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long rho_b,
    unsigned long long eps_b, unsigned long long wd_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float rho = __uint_as_float((unsigned int)rho_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float sa = rho * sq_avg[i] + (1.0f - rho) * gv * gv;
    sq_avg[i] = sa;
    float delta = gv * sqrtf(acc_delta[i] + eps) / sqrtf(sa + eps);
    acc_delta[i] = rho * acc_delta[i] + (1.0f - rho) * delta * delta;
    p[i] -= lr * delta;
}

__global__ void synop_opt_nadam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long mu_t_b, unsigned long long mu_next_b,
    unsigned long long prod_t_b, unsigned long long prod_next_b, unsigned long long bc2_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float mu_t = __uint_as_float((unsigned int)mu_t_b);
    float mu_next = __uint_as_float((unsigned int)mu_next_b);
    float prod_t = __uint_as_float((unsigned int)prod_t_b);
    float prod_next = __uint_as_float((unsigned int)prod_next_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float m_hat = (mu_next * mi) / (1.0f - prod_next) + ((1.0f - mu_t) * gv) / (1.0f - prod_t);
    p[i] -= lr * m_hat / (sqrtf(vi / bc2) + eps);
}

__global__ void synop_opt_radam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long bc1_b, unsigned long long bc2_b,
    unsigned long long r_t_b, unsigned long long rectified
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float bc1 = __uint_as_float((unsigned int)bc1_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float r_t = __uint_as_float((unsigned int)r_t_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / bc1;
    if (rectified) p[i] -= lr * r_t * m_hat / (sqrtf(vi / bc2) + eps);
    else p[i] -= lr * m_hat;
}

__global__ void synop_opt_lion(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b, unsigned long long wd_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    float c = b1 * m[i] + (1.0f - b1) * gv;
    float sgn = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    p[i] = p[i] * (1.0f - lr * wd) - lr * sgn;
    m[i] = b2 * m[i] + (1.0f - b2) * gv;
}

__global__ void synop_opt_unscale_check(
    float* __restrict__ g,
    unsigned int* __restrict__ non_finite_flag,
    unsigned long long n,
    unsigned long long inv_scale_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_s = __uint_as_float((unsigned int)inv_scale_b);
    float v = g[i] * inv_s;
    g[i] = v;
    if (!isfinite(v)) atomicExch(non_finite_flag, 1u);
}

// ---------- PReLU, LogSoftmax, GeGLU ----------

__global__ void synop_opt_prelu_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long n, unsigned long long nw, unsigned long long dim_c, unsigned long long inner
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long ci = (nw == 1ULL) ? 0ULL : ((i / inner) % dim_c);
    float v = x[i];
    out[i] = (v >= 0.0f) ? v : (w[ci] * v);
}

__global__ void synop_opt_prelu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dx,
    float* __restrict__ dw,
    unsigned long long n, unsigned long long nw, unsigned long long dim_c, unsigned long long inner
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long ci = (nw == 1ULL) ? 0ULL : ((i / inner) % dim_c);
    float v = x[i], g = dy[i];
    if (v >= 0.0f) {
        dx[i] = g;
    } else {
        dx[i] = g * w[ci];
        atomicAdd(&dw[ci], g * v);
    }
}

static __device__ __forceinline__ float synop_opt_softplus_f32(float u) {
    if (u <= 0.0f) return log1pf(expf(u));
    return u + log1pf(expf(-u));
}

// Collapse-free Log-Softmax Forward (Barron et al., arXiv:2610.31642):
// Excludes argmax from logsumexp so y[i_max] = -softplus(lse_others) never collapses to 0.
__global__ void synop_opt_log_softmax_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || cols == 0) return;
    unsigned long long base = r * cols;
    float mx = -3.402823466e+38f;
    unsigned long long i_max = 0;
    for (unsigned long long c = 0; c < cols; ++c) {
        float v = x[base + c];
        if (v > mx) {
            mx = v;
            i_max = c;
        }
    }
    float m_other = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (c != i_max) {
            float d = x[base + c] - mx;
            if (d > m_other) m_other = d;
        }
    }
    float sp = 0.0f;
    if (cols > 1 && m_other > -3.0e38f) {
        float sum_other = 0.0f;
        for (unsigned long long c = 0; c < cols; ++c) {
            if (c != i_max) {
                sum_other += expf((x[base + c] - mx) - m_other);
            }
        }
        if (sum_other > 0.0f) {
            sp = synop_opt_softplus_f32(m_other + logf(sum_other));
        }
    }
    for (unsigned long long c = 0; c < cols; ++c) {
        float shifted = (c == i_max) ? 0.0f : (x[base + c] - mx);
        out[base + c] = shifted - sp;
    }
}

// Collapse-free Log-Softmax Backward (Barron et al., arXiv:2610.31642):
// At a = argmax_c y_c, uses dx_a = -sum_{c != a} dy_c - expm1f(y_a) * sum_c dy_c
// so exp(y_a) rounding to 1.0f never zeroes the target logit gradient.
__global__ void synop_opt_log_softmax_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ y,
    float* __restrict__ dx,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || cols == 0) return;
    unsigned long long base = r * cols;
    unsigned long long a = 0;
    float y_max = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float yc = y[base + c];
        if (yc > y_max) {
            y_max = yc;
            a = c;
        }
    }
    float sum_dy_other = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (c != a) sum_dy_other += dy[base + c];
    }
    float sum_dy = sum_dy_other + dy[base + a];
    for (unsigned long long c = 0; c < cols; ++c) {
        if (c == a) {
            dx[base + c] = -sum_dy_other - expm1f(y[base + a]) * sum_dy;
        } else {
            dx[base + c] = dy[base + c] - expf(y[base + c]) * sum_dy;
        }
    }
}

// Cancellation-free & collapse-free Soft-Target Cross-Entropy (Barron et al., arXiv:2610.31642 Sec. 3):
// Given student_logits z_S and teacher_logits z_T [rows, cols], computes exact CE loss and dL/dz_S
// without catastrophic cancellation when z_S ~= z_T (exact 0 gradient when z_S == z_T + const).
__global__ void synop_opt_soft_target_cross_entropy_fwd_bwd(
    const float* __restrict__ z_s,
    const float* __restrict__ z_t,
    float* __restrict__ d_z_s,
    float* __restrict__ row_losses,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || cols == 0) return;
    unsigned long long base = r * cols;

    // 1. Collapse-free log_softmax(z_S) -> (s_imax, s_max, s_sp)
    float s_max = -3.402823466e+38f;
    unsigned long long s_imax = 0;
    float t_max = -3.402823466e+38f;
    unsigned long long t_imax = 0;
    for (unsigned long long c = 0; c < cols; ++c) {
        float vs = z_s[base + c];
        if (vs > s_max) { s_max = vs; s_imax = c; }
        float vt = z_t[base + c];
        if (vt > t_max) { t_max = vt; t_imax = c; }
    }
    float s_m2 = -3.402823466e+38f;
    float t_m2 = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (c != s_imax) s_m2 = fmaxf(s_m2, z_s[base + c] - s_max);
        if (c != t_imax) t_m2 = fmaxf(t_m2, z_t[base + c] - t_max);
    }
    float s_sum = 0.0f;
    float t_sum = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (cols > 1 && c != s_imax && s_m2 > -3.0e38f) s_sum += expf((z_s[base + c] - s_max) - s_m2);
        if (cols > 1 && c != t_imax && t_m2 > -3.0e38f) t_sum += expf((z_t[base + c] - t_max) - t_m2);
    }
    float s_sp = (cols > 1 && s_sum > 0.0f) ? synop_opt_softplus_f32(s_m2 + logf(s_sum)) : 0.0f;
    float t_sp = (cols > 1 && t_sum > 0.0f) ? synop_opt_softplus_f32(t_m2 + logf(t_sum)) : 0.0f;

    // 2. Center delta = z_S - z_T under p = softmax(z_T), plus forward loss = -sum p * log_q
    float mean_delta = 0.0f;
    float loss = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float log_p = ((c == t_imax) ? 0.0f : (z_t[base + c] - t_max)) - t_sp;
        float log_q = ((c == s_imax) ? 0.0f : (z_s[base + c] - s_max)) - s_sp;
        float p = expf(log_p);
        float delta = z_s[base + c] - z_t[base + c];
        mean_delta += p * delta;
        loss += -p * log_q;
    }
    row_losses[r] = loss;

    // 3. Check max centered d for overflow-safe log1p(sum(p * expm1(d)))
    float max_d = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float d = (z_s[base + c] - z_t[base + c]) - mean_delta;
        if (d > max_d) max_d = d;
    }
    bool use_expm1_path = (max_d <= 40.0f);
    float log_z_ratio = 0.0f;
    if (use_expm1_path) {
        float sum_p_expm1_d = 0.0f;
        for (unsigned long long c = 0; c < cols; ++c) {
            float log_p = ((c == t_imax) ? 0.0f : (z_t[base + c] - t_max)) - t_sp;
            float p = expf(log_p);
            float d = (z_s[base + c] - z_t[base + c]) - mean_delta;
            sum_p_expm1_d += p * expm1f(d);
        }
        log_z_ratio = log1pf(sum_p_expm1_d);
    }

    // 4. u = p * expm1(s), sum_u = sum(u), g = (u - q * sum_u) / rows
    float sum_u = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) {
        float log_p = ((c == t_imax) ? 0.0f : (z_t[base + c] - t_max)) - t_sp;
        float log_q = ((c == s_imax) ? 0.0f : (z_s[base + c] - s_max)) - s_sp;
        float p = expf(log_p);
        float s = use_expm1_path
            ? (((z_s[base + c] - z_t[base + c]) - mean_delta) - log_z_ratio)
            : (log_q - log_p);
        float u = (s <= 40.0f) ? (p * expm1f(s)) : (expf(log_q) - p);
        d_z_s[base + c] = u;
        sum_u += u;
    }
    float inv_n = 1.0f / (float)rows;
    for (unsigned long long c = 0; c < cols; ++c) {
        float log_q = ((c == s_imax) ? 0.0f : (z_s[base + c] - s_max)) - s_sp;
        float q = expf(log_q);
        d_z_s[base + c] = (d_z_s[base + c] - q * sum_u) * inv_n;
    }
}

__global__ void synop_opt_geglu_fwd(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gate[i];
    const float K = 0.7978845608f;
    float g = 0.5f * v * (1.0f + tanhf(K * (v + 0.044715f * v * v * v)));
    out[i] = g * up[i];
}

__global__ void synop_opt_geglu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gate[i], u = up[i], go = dy[i];
    const float K = 0.7978845608f;
    float v2 = v * v;
    float th = tanhf(K * (v + 0.044715f * v2 * v));
    float gv = 0.5f * v * (1.0f + th);
    float dgelu = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * K * (1.0f + 3.0f * 0.044715f * v2);
    dgate[i] = go * u * dgelu;
    dup[i] = go * gv;
}

} // extern "C"
