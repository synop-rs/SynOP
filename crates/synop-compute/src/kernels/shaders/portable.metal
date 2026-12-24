#include <metal_stdlib>
using namespace metal;

inline float synop_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort synop_f32_to_bf16_rn(float x) {
    uint bits = as_type<uint>(x);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

inline float synop_load_typed(const device void* ptr, ulong idx, uint dt) {
    if (dt == 0u) return ((const device float*)ptr)[idx];
    if (dt == 1u) return synop_bf16_to_f32(((const device ushort*)ptr)[idx]);
    return float(((const device half*)ptr)[idx]);
}

inline void synop_store_typed(device void* ptr, ulong idx, float val, uint dt) {
    if (dt == 0u) ((device float*)ptr)[idx] = val;
    else if (dt == 1u) ((device ushort*)ptr)[idx] = synop_f32_to_bf16_rn(val);
    else ((device half*)ptr)[idx] = half(val);
}

struct ScalarParams { ulong numel; ulong op_code; ulong scalar_bits; ulong dtype_code; };

kernel void synop_scalar_op_typed(
    const device void* src [[buffer(0)]],
    device void* dst [[buffer(1)]],
    constant ScalarParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ulong(gid) >= p.numel) return;
    uint dt = uint(p.dtype_code);
    float x = synop_load_typed(src, ulong(gid), dt);
    float s = as_type<float>(uint(p.scalar_bits));
    float r = x;
    if (p.op_code == 0ul) r = x + s;
    else if (p.op_code == 1ul) r = x - s;
    else if (p.op_code == 2ul) r = s - x;
    else if (p.op_code == 3ul) r = x * s;
    else if (p.op_code == 4ul) r = x / s;
    else if (p.op_code == 5ul) r = s / x;
    else r = pow(x, s);
    synop_store_typed(dst, ulong(gid), r, dt);
}

struct BinaryParams { ulong numel; ulong op_code; ulong dtype_code; };

kernel void synop_binary_elem_typed(
    const device void* a [[buffer(0)]],
    const device void* b [[buffer(1)]],
    device void* out [[buffer(2)]],
    constant BinaryParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ulong(gid) >= p.numel) return;
    uint dt = uint(p.dtype_code);
    float va = synop_load_typed(a, ulong(gid), dt);
    float vb = synop_load_typed(b, ulong(gid), dt);
    float r = va + vb;
    if (p.op_code == 1ul) r = va - vb;
    else if (p.op_code == 2ul) r = va * vb;
    else if (p.op_code == 3ul) r = va / vb;
    else if (p.op_code == 4ul) r = max(va, vb);
    else if (p.op_code == 5ul) r = min(va, vb);
    synop_store_typed(out, ulong(gid), r, dt);
}

struct MatmulParams { ulong m; ulong n; ulong k; ulong trans_b; ulong dtype_code; };

kernel void synop_matmul_tiled_typed(
    const device void* a [[buffer(0)]],
    const device void* b [[buffer(1)]],
    device void* c [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float tile_a[16][16];
    threadgroup float tile_b[16][16];
    ulong row = ulong(bid.y) * 16ul + ulong(tid.y);
    ulong col = ulong(bid.x) * 16ul + ulong(tid.x);
    uint dt = uint(p.dtype_code);
    float acc = 0.0f;
    for (ulong kt = 0ul; kt < p.k; kt += 16ul) {
        ulong ak = kt + ulong(tid.x);
        ulong bk = kt + ulong(tid.y);
        tile_a[tid.y][tid.x] = (row < p.m && ak < p.k) ? synop_load_typed(a, row * p.k + ak, dt) : 0.0f;
        if (p.trans_b != 0ul) {
            tile_b[tid.y][tid.x] = (col < p.n && bk < p.k) ? synop_load_typed(b, col * p.k + bk, dt) : 0.0f;
        } else {
            tile_b[tid.y][tid.x] = (bk < p.k && col < p.n) ? synop_load_typed(b, bk * p.n + col, dt) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(tile_a[tid.y][i], tile_b[i][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        synop_store_typed(c, row * p.n + col, acc, dt);
    }
}

struct ReduceParams { ulong outer; ulong dim_len; ulong inner; ulong is_mean; ulong dtype_code; };

kernel void synop_reduce_axis_typed(
    const device void* src [[buffer(0)]],
    device void* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.outer * p.inner;
    if (ulong(gid) >= total) return;
    uint dt = uint(p.dtype_code);
    ulong o = ulong(gid) / p.inner;
    ulong in_i = ulong(gid) - o * p.inner;
    ulong base = o * p.dim_len * p.inner + in_i;
    float acc = 0.0f;
    for (ulong k = 0ul; k < p.dim_len; ++k) {
        acc += synop_load_typed(src, base + k * p.inner, dt);
    }
    if (p.is_mean != 0ul && p.dim_len > 0ul) acc /= float(p.dim_len);
    synop_store_typed(dst, ulong(gid), acc, dt);
}

struct SpMMParams { ulong m; ulong n; ulong dtype_code; };

kernel void synop_csr_spmm_typed(
    const device int* crow [[buffer(0)]],
    const device int* col_idx [[buffer(1)]],
    const device void* vals [[buffer(2)]],
    const device void* b [[buffer(3)]],
    device void* c [[buffer(4)]],
    constant SpMMParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    ulong col_n = ulong(gid.x);
    ulong row = ulong(gid.y);
    if (row >= p.m || col_n >= p.n) return;
    uint dt = uint(p.dtype_code);
    int start = crow[row];
    int end = crow[row + 1ul];
    float acc = 0.0f;
    for (int e = start; e < end; ++e) {
        int k = col_idx[e];
        float v = synop_load_typed(vals, ulong(e), dt);
        float bv = synop_load_typed(b, ulong(k) * p.n + col_n, dt);
        acc = fma(v, bv, acc);
    }
    synop_store_typed(c, row * p.n + col_n, acc, dt);
}

struct FftParams { ulong batch; ulong n; ulong inverse; };

kernel void synop_fft_radix2_f32(
    const device float2* inp [[buffer(0)]],
    device float2* out [[buffer(1)]],
    constant FftParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]],
    threadgroup float2* smem [[threadgroup(0)]]
) {
    if (ulong(bid) >= p.batch) return;
    uint N = uint(p.n);
    uint log2n = 0u;
    for (uint t = N; t > 1u; t >>= 1u) log2n++;
    ulong base = ulong(bid) * p.n;
    for (uint i = tid; i < N; i += tpg) {
        uint rev = reverse_bits(i) >> (32u - log2n);
        smem[rev] = inp[base + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sign = (p.inverse != 0ul) ? 1.0f : -1.0f;
    for (uint len = 2u; len <= N; len <<= 1u) {
        uint half_len = len >> 1u;
        float theta = sign * 6.283185307179586f / float(len);
        for (uint idx = tid; idx < (N >> 1u); idx += tpg) {
            uint grp = idx / half_len;
            uint j = idx - grp * half_len;
            uint i0 = grp * len + j;
            uint i1 = i0 + half_len;
            float ang = theta * float(j);
            float2 w = float2(cos(ang), sin(ang));
            float2 a = smem[i0];
            float2 b = smem[i1];
            float2 t = float2(w.x * b.x - w.y * b.y, w.x * b.y + w.y * b.x);
            smem[i0] = a + t;
            smem[i1] = a - t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = (p.inverse != 0ul) ? (1.0f / float(N)) : 1.0f;
    for (uint i = tid; i < N; i += tpg) {
        out[base + ulong(i)] = smem[i] * scale;
    }
}
