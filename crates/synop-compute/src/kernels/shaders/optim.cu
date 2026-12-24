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

__global__ void synop_opt_log_softmax_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * cols;
    float mx = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (x[base + c] > mx) mx = x[base + c];
    }
    float se = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) se += expf(x[base + c] - mx);
    float lse = mx + logf(se);
    for (unsigned long long c = 0; c < cols; ++c) out[base + c] = x[base + c] - lse;
}

__global__ void synop_opt_log_softmax_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ y,
    float* __restrict__ dx,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * cols;
    float s = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) s += dy[base + c];
    for (unsigned long long c = 0; c < cols; ++c) dx[base + c] = dy[base + c] - expf(y[base + c]) * s;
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
