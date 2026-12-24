struct ScalarParams { numel: u32, op_code: u32, scalar: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> s_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> s_dst: array<f32>;
@group(0) @binding(2) var<uniform> s_params: ScalarParams;

@compute @workgroup_size(256)
fn synop_scalar_op_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= s_params.numel) { return; }
    let x = s_src[idx];
    let s = s_params.scalar;
    var r = x;
    if (s_params.op_code == 0u) { r = x + s; }
    else if (s_params.op_code == 1u) { r = x - s; }
    else if (s_params.op_code == 2u) { r = s - x; }
    else if (s_params.op_code == 3u) { r = x * s; }
    else if (s_params.op_code == 4u) { r = x / s; }
    else if (s_params.op_code == 5u) { r = s / x; }
    else { r = pow(x, s); }
    s_dst[idx] = r;
}

struct MatmulParams { m: u32, n: u32, k: u32, trans_b: u32 };
@group(0) @binding(0) var<storage, read> m_a: array<f32>;
@group(0) @binding(1) var<storage, read> m_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_c: array<f32>;
@group(0) @binding(3) var<uniform> m_params: MatmulParams;

var<workgroup> wg_tile_a: array<array<f32, 16>, 16>;
var<workgroup> wg_tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn synop_matmul_tiled_f32(
    @builtin(local_invocation_id) tid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let row = wid.y * 16u + tid.y;
    let col = wid.x * 16u + tid.x;
    var acc: f32 = 0.0;
    var kt: u32 = 0u;
    loop {
        if (kt >= m_params.k) { break; }
        let ak = kt + tid.x;
        let bk = kt + tid.y;
        if (row < m_params.m && ak < m_params.k) {
            wg_tile_a[tid.y][tid.x] = m_a[row * m_params.k + ak];
        } else {
            wg_tile_a[tid.y][tid.x] = 0.0;
        }
        if (m_params.trans_b != 0u) {
            if (col < m_params.n && bk < m_params.k) {
                wg_tile_b[tid.y][tid.x] = m_b[col * m_params.k + bk];
            } else {
                wg_tile_b[tid.y][tid.x] = 0.0;
            }
        } else {
            if (bk < m_params.k && col < m_params.n) {
                wg_tile_b[tid.y][tid.x] = m_b[bk * m_params.n + col];
            } else {
                wg_tile_b[tid.y][tid.x] = 0.0;
            }
        }
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(wg_tile_a[tid.y][i], wg_tile_b[i][tid.x], acc);
        }
        workgroupBarrier();
        kt = kt + 16u;
    }
    if (row < m_params.m && col < m_params.n) {
        m_c[row * m_params.n + col] = acc;
    }
}

struct SpMMParams { m: u32, n: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> sp_crow: array<i32>;
@group(0) @binding(1) var<storage, read> sp_col: array<i32>;
@group(0) @binding(2) var<storage, read> sp_val: array<f32>;
@group(0) @binding(3) var<storage, read> sp_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> sp_c: array<f32>;
@group(0) @binding(5) var<uniform> sp_params: SpMMParams;

@compute @workgroup_size(16, 16, 1)
fn synop_csr_spmm_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col_n = gid.x;
    let row = gid.y;
    if (row >= sp_params.m || col_n >= sp_params.n) { return; }
    let start = sp_crow[row];
    let end = sp_crow[row + 1u];
    var acc: f32 = 0.0;
    for (var e: i32 = start; e < end; e = e + 1) {
        let k = u32(sp_col[e]);
        acc = fma(sp_val[e], sp_b[k * sp_params.n + col_n], acc);
    }
    sp_c[row * sp_params.n + col_n] = acc;
}
