//! Multi-core CPU compute kernels powered by `synop-hal`'s `CpuWorkStealingPool` (`044`)
//! and AVX2+FMA BLIS 6×16 GEMM (`048`).

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

/// Parallel RMSNorm across `[rows, hidden]`: `y[r, j] = x[r, j] * rsqrt(mean(x[r]^2) + eps) * w[j]`.
pub fn cpu_rmsnorm_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
    rstd_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let rank = x.rank();
    let hidden = x.dims()[rank - 1];
    let rows = x.numel() / hidden;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let rstd_s = match rstd_out {
        Some(rt) => Some(&mut rt.as_host_f32_mut()?[..rows]),
        None => None,
    };

    cpu.pool().parallel_for_opt_2_chunks_mut(
        &mut ys[..rows * hidden],
        hidden,
        rstd_s,
        1,
        8,
        |r, out_row, rstd_slot| {
            let base = r * hidden;
            let row = &xs[base..base + hidden];
            let mut ss = 0.0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss / (hidden as f32) + eps).sqrt();
            if let Some(rs) = rstd_slot {
                rs[0] = inv;
            }
            for j in 0..hidden {
                out_row[j] = row[j] * inv * ws[j];
            }
        },
    );
    Ok(())
}

/// Parallel NeoX half-split RoPE on `[B, H, S, D]` (`D` even).
pub fn cpu_rope_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = x.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    if d % 2 != 0 {
        return Err(ComputeError::InvalidArgument("RoPE head_dim must be even"));
    }
    let half = d / 2;
    let total_vecs = b * h * s;
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..total_vecs * d], d, 16, |v, dst| {
            let pos = (v % s) + pos_offset;
            let base = v * d;
            let src = &xs[base..base + d];
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / (d as f32));
                let angle = (pos as f32) * freq;
                let (sn, cs) = angle.sin_cos();
                let x0 = src[i];
                let x1 = src[i + half];
                dst[i] = x0 * cs - x1 * sn;
                dst[i + half] = x0 * sn + x1 * cs;
            }
        });
    Ok(())
}

/// Parallel numerically stable Softmax over the last dimension `[rows, cols]`.
pub fn cpu_softmax_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..rows * cols], cols, 8, |r, dst| {
            let base = r * cols;
            let row = &xs[base..base + cols];
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v == f32::NEG_INFINITY {
                dst.fill(0.0);
                return;
            }
            let mut sum = 0.0f32;
            for j in 0..cols {
                let e = (row[j] - max_v).exp();
                dst[j] = e;
                sum += e;
            }
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0f32 / sum;
                for j in 0..cols {
                    dst[j] *= inv;
                }
            } else {
                dst.fill(0.0);
            }
        });
    Ok(())
}

/// Parallel fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn cpu_swiglu_f32(
    cpu: &CpuDevice,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_slice_mut(&mut ys[..n], 2048, |i0, dst| {
            for (k, slot) in dst.iter_mut().enumerate() {
                let g = gs[i0 + k];
                let silu = g / (1.0f32 + (-g).exp());
                *slot = silu * us[i0 + k];
            }
        });
    Ok(())
}

/// Parallel elementwise residual addition `out[i] = a[i] + b[i]`.
pub fn cpu_add_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let a_s = a.as_host_f32()?;
    let b_s = b.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_slice_mut(&mut ys[..n], 4096, |i0, dst| {
            for (k, slot) in dst.iter_mut().enumerate() {
                *slot = a_s[i0 + k] + b_s[i0 + k];
            }
        });
    Ok(())
}

/// Multi-core BLIS 6×16 AVX2+FMA MatMul supporting 2D and batched 3D/4D + optional `transpose_b`.
pub fn cpu_matmul_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = (ad[ra - 2], ad[ra - 1]);
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);

    let a_s = a.as_host_f32()?;
    let b_s = b.as_host_f32()?;
    let c_s = out.as_host_f32_mut()?;

    // Pack transposed B into contiguous `[K, N]` per batch when `transpose_b == true` so BLIS 6x16 runs full speed.
    let mut b_contig = Vec::new();
    for bi in 0..batch_out {
        let ai = bi % batch_a;
        let b_idx = bi % batch_b;
        let a_slice = &a_s[ai * m * k..(ai + 1) * m * k];
        let b_raw = &b_s[b_idx * k * n..(b_idx + 1) * k * n];
        let c_slice = &mut c_s[bi * m * n..(bi + 1) * m * n];
        if transpose_b {
            b_contig.resize(k * n, 0.0f32);
            for row in 0..n {
                for col in 0..k {
                    b_contig[col * n + row] = b_raw[row * k + col];
                }
            }
            cpu.gemm_f32_parallel(m, n, k, 1.0, a_slice, &b_contig, 0.0, c_slice);
        } else {
            cpu.gemm_f32_parallel(m, n, k, 1.0, a_slice, b_raw, 0.0, c_slice);
        }
    }
    Ok(())
}

/// Multi-core FlashAttention-style Online Softmax SDPA with zero-copy GQA, zero-copy KV-Cache
/// striding (`kv_stride = k.dims()[2]`, `valid_kv_len <= kv_stride`), bottom-right aligned causal
/// mask (`j <= i + (valid_kv_len - s_q)` for chunked prefill & decode), and FP32 `ln` LSE.
#[allow(clippy::too_many_arguments)]
pub fn cpu_flash_sdpa_f32_strided(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, kv_stride) = (kd[1], kd[2]);
    let s_kv = valid_kv_len;
    if s_kv > kv_stride {
        return Err(ComputeError::InvalidArgument("valid_kv_len exceeds KV cache stride"));
    }
    let gqa_ratio = h_q / h_kv;
    let causal_offset = s_kv.saturating_sub(s_q);

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let total_rows = b * h_q * s_q;
    let lse_s = match lse_out {
        Some(lt) => Some(&mut lt.as_host_f32_mut()?[..total_rows]),
        None => None,
    };

    // Fast safe-Rust ISA-dispatched (AVX2/NEON/Scalar) parallel (Head x Q-Block) GEMM + Causal Skip!
    // Pre-transposes K once per KV-head into a reusable pool buffer and uses thread-local score scratch
    // to achieve ZERO per-call `mmap`/`munmap` TLB shootdowns across all CPU architectures.
    if s_q >= 32 && s_kv >= 32 && s_kv <= 2048 {
        thread_local! {
            static SDPA_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        static SDPA_KT_POOL: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(Vec::new());

        let block_q = if s_q % 64 == 0 && s_kv >= 512 {
            64usize
        } else if s_q % 32 == 0 {
            32usize
        } else {
            64usize
        };
        let q_blocks = s_q.div_ceil(block_q);
        let total_heads = b * h_q;
        let total_kv_heads = b * h_kv;
        // For short sequences (s_kv <= 256), a single parallel barrier with thread-local K transpose
        // avoids the second barrier overhead while staying L1/L2-resident.
        if s_q % block_q == 0 && s_kv <= 256 {
            let chunk_o = block_q * d;
            cpu.pool().parallel_for_opt_2_chunks_mut(
                &mut os[..total_rows * d],
                chunk_o,
                lse_s,
                block_q,
                1,
                |task_id, o_blk, mut lse_blk| {
                    let bh = task_id / q_blocks;
                    let qb = task_id % q_blocks;
                    let bi = bh / h_q;
                    let hq = bh % h_q;
                    let hkv = hq / gqa_ratio;
                    let q_start = qb * block_q;
                    let k_end = if is_causal {
                        (causal_offset + q_start + block_q).min(s_kv)
                    } else {
                        s_kv
                    };
                    if k_end == 0 {
                        o_blk.fill(0.0);
                        if let Some(lb) = lse_blk {
                            lb.fill(f32::NEG_INFINITY);
                        }
                        return;
                    }
                    let q_off = (bh * s_q + q_start) * d;
                    let kv_off = (bi * h_kv + hkv) * kv_stride * d;
                    let q_blk = &qs[q_off..q_off + block_q * d];
                    let k_head = &ks[kv_off..kv_off + k_end * d];
                    let v_head = &vs[kv_off..kv_off + k_end * d];

                    SDPA_SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let (ref mut k_t_vec, ref mut scores_vec) = *guard;
                        let kt_len = d * k_end;
                        let sc_len = block_q * k_end;
                        if k_t_vec.len() < kt_len {
                            k_t_vec.resize(kt_len, 0.0);
                        }
                        if scores_vec.len() < sc_len {
                            scores_vec.resize(sc_len, 0.0);
                        }
                        let k_t = &mut k_t_vec[..kt_len];
                        let scores = &mut scores_vec[..sc_len];

                        for kj in 0..k_end {
                            let row = &k_head[kj * d..(kj + 1) * d];
                            for di in 0..d {
                                k_t[di * k_end + kj] = row[di];
                            }
                        }
                        cpu.gemm_f32(block_q, k_end, d, scale, q_blk, k_t, 0.0, scores);

                        for qi_local in 0..block_q {
                            let qi = q_start + qi_local;
                            let valid_cols = if is_causal {
                                (qi + 1 + causal_offset).min(k_end)
                            } else {
                                k_end
                            };
                            let row = &mut scores[qi_local * k_end..(qi_local + 1) * k_end];
                            let lse_val = cpu.softmax_row_f32(&mut row[..valid_cols]);
                            if valid_cols < k_end {
                                row[valid_cols..].fill(0.0);
                            }
                            if let Some(ref mut lb) = lse_blk {
                                lb[qi_local] = lse_val;
                            }
                        }
                        cpu.gemm_f32(block_q, d, k_end, 1.0, scores, v_head, 0.0, o_blk);
                    });
                },
            );
            let _ = (total_heads, total_kv_heads);
            return Ok(());
        }
        if s_q % block_q == 0 {
            let kt_head_len = d * s_kv;
            let kt_total_len = total_kv_heads * kt_head_len;
            let mut k_t_all = SDPA_KT_POOL
                .lock()
                .map(|mut g| core::mem::take(&mut *g))
                .unwrap_or_default();
            if k_t_all.len() < kt_total_len {
                k_t_all.resize(kt_total_len, 0.0f32);
            }
            // Pre-transpose K ONCE across ALL physical cores (tile by d-row blocks so even 8 KV heads saturate 24+ cores!).
            let d_tile = 8usize;
            if d % d_tile == 0 {
                let tiles_per_head = d / d_tile;
                let tile_elems = d_tile * s_kv;
                cpu.pool().parallel_for_chunks_mut(
                    &mut k_t_all[..kt_total_len],
                    tile_elems,
                    1,
                    |t_idx, kt_tile| {
                        let bhkv = t_idx / tiles_per_head;
                        let dt = (t_idx % tiles_per_head) * d_tile;
                        let kv_off = bhkv * kv_stride * d;
                        let k_head = &ks[kv_off..kv_off + s_kv * d];
                        for kj in 0..s_kv {
                            let base = kj * d + dt;
                            for r in 0..d_tile {
                                kt_tile[r * s_kv + kj] = k_head[base + r];
                            }
                        }
                    },
                );
            } else {
                cpu.pool().parallel_for_chunks_mut(
                    &mut k_t_all[..kt_total_len],
                    kt_head_len,
                    1,
                    |bhkv, kt_head| {
                        let kv_off = bhkv * kv_stride * d;
                        let k_head = &ks[kv_off..kv_off + s_kv * d];
                        for kj in 0..s_kv {
                            let row = &k_head[kj * d..(kj + 1) * d];
                            for di in 0..d {
                                kt_head[di * s_kv + kj] = row[di];
                            }
                        }
                    },
                );
            }

            let k_t_ref = &k_t_all[..kt_total_len];
            // Reverse-causal scheduling: dispatch heaviest Q-blocks (largest k_end) first across
            // disjoint output blocks (using `parallel_for_opt_2_chunks_mut` with fine grain=1).
            // For causal attention we iterate in reverse task order by splitting into `total_tasks`
            // atomic items via `parallel_for_opt_2_chunks_mut` with reversed block mapping when non-causal,
            // or direct fine-grained chunks of size 1 (`block_q = 32` gives 128+ balanced tasks!).
            let eff_block_q = if is_causal && s_q % 32 == 0 { 32usize } else { block_q };
            let eff_q_blocks = s_q / eff_block_q;
            let chunk_o = eff_block_q * d;
            cpu.pool().parallel_for_opt_2_chunks_mut(
                &mut os[..total_rows * d],
                chunk_o,
                lse_s,
                eff_block_q,
                1,
                |task_id, o_blk, mut lse_blk| {
                    let bh = task_id / eff_q_blocks;
                    let qb = task_id % eff_q_blocks;
                    let bi = bh / h_q;
                    let hq = bh % h_q;
                    let hkv = hq / gqa_ratio;
                    let q_start = qb * eff_block_q;
                    let k_end = if is_causal {
                        (causal_offset + q_start + eff_block_q).min(s_kv)
                    } else {
                        s_kv
                    };
                    if k_end == 0 {
                        o_blk.fill(0.0);
                        if let Some(lb) = lse_blk {
                            lb.fill(f32::NEG_INFINITY);
                        }
                        return;
                    }
                    let q_off = (bh * s_q + q_start) * d;
                    let bhkv = bi * h_kv + hkv;
                    let kv_off = bhkv * kv_stride * d;
                    let q_blk = &qs[q_off..q_off + eff_block_q * d];
                    let k_t_head = &k_t_ref[bhkv * kt_head_len..(bhkv + 1) * kt_head_len];
                    let v_head = &vs[kv_off..kv_off + k_end * d];

                    SDPA_SCRATCH.with(|cell| {
                        let mut guard = cell.borrow_mut();
                        let (_, ref mut scores_vec) = *guard;
                        let sc_len = eff_block_q * k_end;
                        if scores_vec.len() < sc_len {
                            scores_vec.resize(sc_len, 0.0);
                        }
                        let scores = &mut scores_vec[..sc_len];

                        // Strided GEMM reads K^T[0..d, 0..k_end] directly with ldb = s_kv (zero copy!)
                        cpu.gemm_f32_strided(
                            eff_block_q, k_end, d, scale, q_blk, d, k_t_head, s_kv, 0.0, scores, k_end,
                        );

                        for qi_local in 0..eff_block_q {
                            let qi = q_start + qi_local;
                            let valid_cols = if is_causal {
                                (qi + 1 + causal_offset).min(k_end)
                            } else {
                                k_end
                            };
                            let row = &mut scores[qi_local * k_end..(qi_local + 1) * k_end];
                            let lse_val = cpu.softmax_row_f32(&mut row[..valid_cols]);
                            if valid_cols < k_end {
                                row[valid_cols..].fill(0.0);
                            }
                            if let Some(ref mut lb) = lse_blk {
                                lb[qi_local] = lse_val;
                            }
                        }

                        cpu.gemm_f32(eff_block_q, d, k_end, 1.0, scores, v_head, 0.0, o_blk);
                    });
                },
            );
            if let Ok(mut g) = SDPA_KT_POOL.lock() {
                if k_t_all.capacity() > g.capacity() {
                    *g = k_t_all;
                }
            }
            let _ = total_heads;
            return Ok(());
        }

        // General non-multiple-of-64 s_q: 1-barrier head-parallel SIMD GEMM + SIMD softmax
        cpu.pool().parallel_for_opt_2_chunks_mut(
            &mut os[..total_rows * d],
            s_q * d,
            lse_s,
            s_q,
            1,
            |bh, o_head, mut lse_head| {
                let bi = bh / h_q;
                let hq = bh % h_q;
                let hkv = hq / gqa_ratio;
                let q_off = bh * s_q * d;
                let kv_off = (bi * h_kv + hkv) * kv_stride * d;
                let q_head = &qs[q_off..q_off + s_q * d];
                let k_head = &ks[kv_off..kv_off + s_kv * d];
                let v_head = &vs[kv_off..kv_off + s_kv * d];

                SDPA_SCRATCH.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let (ref mut k_t_vec, ref mut scores_vec) = *guard;
                    let kt_len = d * s_kv;
                    let sc_len = s_q * s_kv;
                    if k_t_vec.len() < kt_len {
                        k_t_vec.resize(kt_len, 0.0);
                    }
                    if scores_vec.len() < sc_len {
                        scores_vec.resize(sc_len, 0.0);
                    }
                    let k_t = &mut k_t_vec[..kt_len];
                    let scores = &mut scores_vec[..sc_len];

                    for kj in 0..s_kv {
                        let row = &k_head[kj * d..(kj + 1) * d];
                        for di in 0..d {
                            k_t[di * s_kv + kj] = row[di];
                        }
                    }
                    cpu.gemm_f32(s_q, s_kv, d, scale, q_head, k_t, 0.0, scores);

                    for qi in 0..s_q {
                        let valid_cols = if is_causal {
                            (qi + 1 + causal_offset).min(s_kv)
                        } else {
                            s_kv
                        };
                        let row = &mut scores[qi * s_kv..(qi + 1) * s_kv];
                        let lse_val = cpu.softmax_row_f32(&mut row[..valid_cols]);
                        if valid_cols < s_kv {
                            row[valid_cols..].fill(0.0);
                        }
                        if let Some(ref mut lh) = lse_head {
                            lh[qi] = lse_val;
                        }
                    }
                    cpu.gemm_f32(s_q, d, s_kv, 1.0, scores, v_head, 0.0, o_head);
                });
            },
        );
        return Ok(());
    }

    cpu.pool().parallel_for_opt_2_chunks_mut(
        &mut os[..total_rows * d],
        d,
        lse_s,
        1,
        8,
        |r, out_row, lse_slot| {
            let qi = r % s_q;
            let bh = r / s_q;
            let hq = bh % h_q;
            let bi = bh / h_q;
            let hkv = hq / gqa_ratio;

            let q_base = ((bi * h_q + hq) * s_q + qi) * d;
            let kv_head_base = (bi * h_kv + hkv) * kv_stride * d;
            let q_row = &qs[q_base..q_base + d];

            let max_kv = if is_causal {
                (qi + 1 + causal_offset).min(s_kv)
            } else {
                s_kv
            };

            let mut m_i = f32::NEG_INFINITY;
            let mut l_i = 0.0f32;
            out_row.fill(0.0f32);
            const BLOCK_K: usize = 64;
            let mut scores = [0.0f32; BLOCK_K];
            let mut k_start = 0usize;
            while k_start < max_kv {
                let blen = (max_kv - k_start).min(BLOCK_K);
                let mut tile_max = f32::NEG_INFINITY;
                for j in 0..blen {
                    let k_row = &ks[kv_head_base + (k_start + j) * d..kv_head_base + (k_start + j + 1) * d];
                    let mut dot = 0.0f32;
                    for x in 0..d {
                        dot += q_row[x] * k_row[x];
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > tile_max {
                        tile_max = sc;
                    }
                }
                if tile_max == f32::NEG_INFINITY {
                    k_start += blen;
                    continue;
                }
                let m_new = m_i.max(tile_max);
                if m_i.is_finite() && m_new > m_i {
                    let alpha = (m_i - m_new).exp();
                    for v in out_row.iter_mut() {
                        *v *= alpha;
                    }
                    l_i *= alpha;
                }
                m_i = m_new;
                let mut tile_sum = 0.0f32;
                for j in 0..blen {
                    let p = (scores[j] - m_i).exp();
                    tile_sum += p;
                    let v_row = &vs[kv_head_base + (k_start + j) * d..kv_head_base + (k_start + j + 1) * d];
                    for x in 0..d {
                        out_row[x] += p * v_row[x];
                    }
                }
                l_i += tile_sum;
                k_start += blen;
            }

            if l_i > 0.0 && l_i.is_finite() {
                let inv_l = 1.0f32 / l_i;
                for v in out_row.iter_mut() {
                    *v *= inv_l;
                }
                if let Some(ls) = lse_slot {
                    ls[0] = m_i + l_i.ln();
                }
            } else {
                out_row.fill(0.0f32);
                if let Some(ls) = lse_slot {
                    ls[0] = f32::NEG_INFINITY;
                }
            }
        },
    );
    Ok(())
}


/// Parallel 4D axis 1<->2 transpose: `[B, D1, D2, D3] -> [B, D2, D1, D3]` (attention layout transform).
pub fn cpu_transpose_12_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims();
    let (b, d1, d2, d3) = (d[0], d[1], d[2], d[3]);
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let total = b * d1 * d2;
    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..total * d3], d3, 16, |out_idx, dst_chunk| {
            let j1 = out_idx % d1;
            let t = out_idx / d1;
            let j2 = t % d2;
            let bi = t / d2;
            let src_off = ((bi * d1 + j1) * d2 + j2) * d3;
            dst_chunk.copy_from_slice(&xs[src_off..src_off + d3]);
        });
    Ok(())
}

#[inline]
fn convert_f32_to_bf16_slice(cpu: &CpuDevice, src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    if n >= 8192 {
        cpu.pool().parallel_for_slice_mut(&mut dst[..n], 4096, |i0, out| {
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = synop_dtype::BF16::from_f32_const(src[i0 + k]).to_bits();
            }
        });
    } else {
        for (s, d) in src[..n].iter().zip(dst[..n].iter_mut()) {
            *d = synop_dtype::BF16::from_f32_const(*s).to_bits();
        }
    }
}

#[inline]
fn convert_bf16_to_f32_slice(cpu: &CpuDevice, src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    if n >= 8192 {
        cpu.pool().parallel_for_slice_mut(&mut dst[..n], 4096, |i0, out| {
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = synop_dtype::BF16::from_bits(src[i0 + k]).to_f32_const();
            }
        });
    } else {
        for (s, d) in src[..n].iter().zip(dst[..n].iter_mut()) {
            *d = synop_dtype::BF16::from_bits(*s).to_f32_const();
        }
    }
}

/// Safe parallel F32 -> BF16 RNE cast (branchless auto-vectorized AVX2 via `synop_dtype::BF16`).
pub fn cpu_cast_f32_to_bf16(
    cpu: &CpuDevice,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let s = src.as_host_f32()?;
    let d = dst.as_host_u16_mut()?;
    convert_f32_to_bf16_slice(cpu, s, d);
    Ok(())
}

/// Safe parallel BF16 -> F32 cast (branchless auto-vectorized AVX2 via `synop_dtype::BF16`).
pub fn cpu_cast_bf16_to_f32(
    cpu: &CpuDevice,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let s = src.as_host_u16()?;
    let d = dst.as_host_f32_mut()?;
    convert_bf16_to_f32_slice(cpu, s, d);
    Ok(())
}

/// General Multi-core BLIS 6×16 AVX2+FMA MatMul supporting `transpose_a`, `transpose_b`,
/// arbitrary 2D/3D/4D batches, AND `F32` / `BF16` dtypes!
pub fn cpu_matmul_general(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = if transpose_a {
        (ad[ra - 1], ad[ra - 2])
    } else {
        (ad[ra - 2], ad[ra - 1])
    };
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);

    // Promote BF16 inputs on CPU via safe auto-vectorized bf16->f32 if needed.
    let a_f32_owned: Vec<f32>;
    let a_s: &[f32] = if a.dtype() == synop_dtype::ScalarDType::BF16 {
        let raw = a.as_host_u16()?;
        a_f32_owned = {
            let mut v = vec![0.0f32; raw.len()];
            convert_bf16_to_f32_slice(cpu, raw, &mut v);
            v
        };
        &a_f32_owned
    } else {
        a.as_host_f32()?
    };

    let b_f32_owned: Vec<f32>;
    let b_s: &[f32] = if b.dtype() == synop_dtype::ScalarDType::BF16 {
        let raw = b.as_host_u16()?;
        b_f32_owned = {
            let mut v = vec![0.0f32; raw.len()];
            convert_bf16_to_f32_slice(cpu, raw, &mut v);
            v
        };
        &b_f32_owned
    } else {
        b.as_host_f32()?
    };

    let mut c_f32_tmp: Vec<f32> = if out.dtype() == synop_dtype::ScalarDType::BF16 {
        vec![0.0f32; out.numel()]
    } else {
        Vec::new()
    };
    let c_s: &mut [f32] = if out.dtype() == synop_dtype::ScalarDType::BF16 {
        &mut c_f32_tmp
    } else {
        out.as_host_f32_mut()?
    };

    let mut a_contig = Vec::new();
    let mut b_contig = Vec::new();
    for bi in 0..batch_out {
        let ai = bi % batch_a;
        let b_idx = bi % batch_b;
        let a_raw = &a_s[ai * m * k..(ai + 1) * m * k];
        let b_raw = &b_s[b_idx * k * n..(b_idx + 1) * k * n];
        let c_slice = &mut c_s[bi * m * n..(bi + 1) * m * n];

        let a_use: &[f32] = if transpose_a {
            a_contig.resize(m * k, 0.0f32);
            // a_raw is [K, M] -> transpose to [M, K]
            for kk in 0..k {
                for mm in 0..m {
                    a_contig[mm * k + kk] = a_raw[kk * m + mm];
                }
            }
            &a_contig
        } else {
            a_raw
        };

        let b_use: &[f32] = if transpose_b {
            b_contig.resize(k * n, 0.0f32);
            // b_raw is [N, K] -> transpose to [K, N]
            for nn in 0..n {
                for kk in 0..k {
                    b_contig[kk * n + nn] = b_raw[nn * k + kk];
                }
            }
            &b_contig
        } else {
            b_raw
        };

        cpu.gemm_f32_parallel(m, n, k, 1.0, a_use, b_use, 0.0, c_slice);
    }

    if out.dtype() == synop_dtype::ScalarDType::BF16 {
        let dst = out.as_host_u16_mut()?;
        convert_f32_to_bf16_slice(cpu, &c_f32_tmp, dst);
    }
    Ok(())
}

/// Exact RMSNorm Backward: `(dy, x, weight, rstd) -> (dx, dweight)`.
pub fn cpu_rmsnorm_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dweight: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let rs = rstd.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;

    // 1. Parallel dx across rows.
    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..rows * hidden], hidden, 8, |r, out_row| {
            let base = r * hidden;
            let inv = rs[r];
            let inv2 = inv * inv;
            let mut dot_gx = 0.0f32;
            for j in 0..hidden {
                dot_gx += (dys[base + j] * ws[j]) * xs[base + j];
            }
            let c = dot_gx / (hidden as f32);
            for j in 0..hidden {
                out_row[j] = inv * (dys[base + j] * ws[j] - inv2 * c * xs[base + j]);
            }
        });

    // 2. Parallel dweight reduction over hidden columns.
    let dws = dweight.as_host_f32_mut()?;
    cpu.pool()
        .parallel_for_slice_mut(&mut dws[..hidden], 32, |j0, dw_chunk| {
            for (k, slot) in dw_chunk.iter_mut().enumerate() {
                let j = j0 + k;
                let mut acc = 0.0f32;
                for r in 0..rows {
                    let idx = r * hidden + j;
                    acc += dys[idx] * xs[idx] * rs[r];
                }
                *slot = acc;
            }
        });
    Ok(())
}

/// Exact RoPE Backward (inverse rotation `-angle`): `dy -> dx`.
pub fn cpu_rope_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = dy.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let half = d / 2;
    let total_vecs = b * h * s;
    let dys = dy.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..total_vecs * d], d, 16, |v, dst| {
            let pos = (v % s) + pos_offset;
            let base = v * d;
            let src = &dys[base..base + d];
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / (d as f32));
                let angle = (pos as f32) * freq;
                let (sn, cs) = angle.sin_cos();
                let g0 = src[i];
                let g1 = src[i + half];
                dst[i] = g0 * cs + g1 * sn;
                dst[i + half] = -g0 * sn + g1 * cs;
            }
        });
    Ok(())
}

/// Exact Softmax Backward: `(dy, y) -> dx`.
pub fn cpu_softmax_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let dys = dy.as_host_f32()?;
    let ys = y.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut dxs[..rows * cols], cols, 8, |r, out_row| {
            let base = r * cols;
            let mut dot = 0.0f32;
            for j in 0..cols {
                dot += dys[base + j] * ys[base + j];
            }
            for j in 0..cols {
                out_row[j] = ys[base + j] * (dys[base + j] - dot);
            }
        });
    Ok(())
}

/// Exact SwiGLU Backward: `(dy, gate, up) -> (dgate, dup)`.
pub fn cpu_swiglu_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let dys = dy.as_host_f32()?;
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let dgs = dgate.as_host_f32_mut()?;
    let dus = dup.as_host_f32_mut()?;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut dgs[..n],
        1,
        &mut dus[..n],
        1,
        2048,
        |i, dg_slot, du_slot| {
            let g = gs[i];
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            let silu = g * sig;
            let dsilu = sig * (1.0f32 + g * (1.0f32 - sig));
            let go = dys[i];
            dg_slot[0] = go * us[i] * dsilu;
            du_slot[0] = go * silu;
        },
    );
    Ok(())
}

/// Exact FlashAttention-2 Backward with Zero-Copy GQA & Causal Mask:
/// `(dO, Q, K, V, O, LSE) -> (dQ, dK, dV)`.
pub fn cpu_flash_sdpa_bwd_f32(
    cpu: &CpuDevice,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
    scale: f32,
    dq: &mut DenseTensor,
    dk: &mut DenseTensor,
    dv: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    let gqa = h_q / h_kv;

    let dos = do_t.as_host_f32()?;
    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = o.as_host_f32()?;
    let lses = lse.as_host_f32()?;

    let dq_s = dq.as_host_f32_mut()?;
    let dk_s = dk.as_host_f32_mut()?;
    let dv_s = dv.as_host_f32_mut()?;

    if s_kv == 0 {
        dq_s.fill(0.0f32);
        return Ok(());
    }
    if s_q == 0 {
        dk_s.fill(0.0f32);
        dv_s.fill(0.0f32);
        return Ok(());
    }

    // Precompute D_i = rowsum(dO_i * O_i) for every (b, h_q, q_i)
    let mut d_vec = vec![0.0f32; b * h_q * s_q];
    for r in 0..(b * h_q * s_q) {
        let base = r * d;
        let mut acc = 0.0f32;
        for x in 0..d {
            acc += dos[base + x] * os[base + x];
        }
        d_vec[r] = acc;
    }

    // Parallel over (b, h_kv) groups so each worker exclusively owns its dK[b, h_kv], dV[b, h_kv]
    // and its group of dQ[b, h_kv*gqa .. (h_kv+1)*gqa] -> ZERO atomics, 100% deterministic!
    let total_kv_heads = b * h_kv;
    let causal_offset = s_kv.saturating_sub(s_q);
    let q_group_len = gqa * s_q * d;
    let kv_head_len = s_kv * d;
    let d_vec_ref = &d_vec;
    cpu.pool().parallel_for_3_chunks_mut(
        &mut dq_s[..total_kv_heads * q_group_len],
        q_group_len,
        &mut dk_s[..total_kv_heads * kv_head_len],
        kv_head_len,
        &mut dv_s[..total_kv_heads * kv_head_len],
        kv_head_len,
        1,
        |bhkv, dq_group, dk_head, dv_head| {
            let bi = bhkv / h_kv;
            let hkv = bhkv % h_kv;
            let kv_base = bhkv * kv_head_len;

            dk_head.fill(0.0f32);
            dv_head.fill(0.0f32);
            dq_group.fill(0.0f32);

            for g in 0..gqa {
                let hq = hkv * gqa + g;
                let bhq = bi * h_q + hq;
                let q_head_base = bhq * s_q * d;
                let dq_head = &mut dq_group[g * s_q * d..(g + 1) * s_q * d];

                for qi in 0..s_q {
                    let row_idx = bhq * s_q + qi;
                    let lse_i = lses[row_idx];
                    if !lse_i.is_finite() {
                        continue;
                    }
                    let d_i = d_vec_ref[row_idx];
                    let q_row = &qs[q_head_base + qi * d..q_head_base + (qi + 1) * d];
                    let do_row = &dos[q_head_base + qi * d..q_head_base + (qi + 1) * d];
                    let dq_row = &mut dq_head[qi * d..(qi + 1) * d];

                    let max_kv = if is_causal {
                        (qi + 1 + causal_offset).min(s_kv)
                    } else {
                        s_kv
                    };
                    for kj in 0..max_kv {
                        let k_row = &ks[kv_base + kj * d..kv_base + (kj + 1) * d];
                        let v_row = &vs[kv_base + kj * d..kv_base + (kj + 1) * d];
                        let mut dot = 0.0f32;
                        let mut dp = 0.0f32;
                        for x in 0..d {
                            dot += q_row[x] * k_row[x];
                            dp += do_row[x] * v_row[x];
                        }
                        let p = (dot * scale - lse_i).exp();
                        let ds = scale * p * (dp - d_i);

                        let dk_row = &mut dk_head[kj * d..(kj + 1) * d];
                        let dv_row = &mut dv_head[kj * d..(kj + 1) * d];
                        for x in 0..d {
                            dq_row[x] += ds * k_row[x];
                            dk_row[x] += ds * q_row[x];
                            dv_row[x] += p * do_row[x];
                        }
                    }
                }
            }
        },
    );
    Ok(())
}

/// Numerically stable Fused Cross-Entropy Forward + Backward:
/// `logits[N, V]`, `targets[N] (U32)` -> `(mean_loss, dlogits[N, V])`.
pub fn cpu_cross_entropy_fwd_bwd_f32(
    cpu: &CpuDevice,
    logits: &DenseTensor,
    targets: &DenseTensor,
    dlogits: &mut DenseTensor,
) -> ComputeResult<f32> {
    let dims = logits.dims();
    let (n, vocab) = (dims[0], dims[1]);
    let ls = logits.as_host_f32()?;
    let ts = targets.as_host_u32()?;
    let dls = dlogits.as_host_f32_mut()?;

    let mut row_losses = vec![0.0f32; n];
    let inv_n = 1.0f32 / (n as f32);

    cpu.pool().parallel_for_2_chunks_mut(
        &mut dls[..n * vocab],
        vocab,
        &mut row_losses[..n],
        1,
        8,
        |r, out_row, loss_slot| {
            let base = r * vocab;
            let row = &ls[base..base + vocab];
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            if max_v == f32::NEG_INFINITY {
                out_row.fill(0.0);
                loss_slot[0] = 0.0;
                return;
            }
            let mut sum_e = 0.0f32;
            for j in 0..vocab {
                let e = (row[j] - max_v).exp();
                out_row[j] = e;
                sum_e += e;
            }
            if !(sum_e > 0.0 && sum_e.is_finite()) {
                out_row.fill(0.0);
                loss_slot[0] = 0.0;
                return;
            }
            let inv_sum = 1.0f32 / sum_e;
            let tgt = ts[r] as usize;
            loss_slot[0] = -(row[tgt] - max_v - sum_e.ln());
            for j in 0..vocab {
                let mut g = out_row[j] * inv_sum;
                if j == tgt {
                    g -= 1.0f32;
                }
                out_row[j] = g * inv_n;
            }
        },
    );

    let mean_loss = row_losses.iter().sum::<f32>() * inv_n;
    Ok(mean_loss)
}

/// Fused Decoupled Weight-Decay AdamW Parameter Update (in-place on CPU).
#[allow(clippy::too_many_arguments)]
pub fn cpu_adamw_step_f32(
    cpu: &CpuDevice,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let gs = grad.as_host_f32()?;
    let ps = param.as_host_f32_mut()?;
    let ms = m.as_host_f32_mut()?;
    let vs = v.as_host_f32_mut()?;

    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let decay_mul = 1.0f32 - lr * weight_decay;

    cpu.pool().parallel_for_3_chunks_mut(
        &mut ps[..n],
        1,
        &mut ms[..n],
        1,
        &mut vs[..n],
        1,
        4096,
        |i, p_slot, m_slot, v_slot| {
            let g = gs[i];
            let m_new = beta1 * m_slot[0] + (1.0f32 - beta1) * g;
            let v_new = beta2 * v_slot[0] + (1.0f32 - beta2) * g * g;
            m_slot[0] = m_new;
            v_slot[0] = v_new;
            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            p_slot[0] = p_slot[0] * decay_mul - lr * m_hat / (v_hat.sqrt() + eps);
        },
    );
    Ok(())
}


fn decode_host_token_indices(ids: &DenseTensor, vocab: usize) -> ComputeResult<Vec<usize>> {
    match ids.dtype() {
        synop_dtype::ScalarDType::U32 => {
            let s = ids.as_host_u32()?;
            let mut out = Vec::with_capacity(s.len());
            for &v in s {
                let idx = v as usize;
                if idx >= vocab {
                    return Err(ComputeError::InvalidArgument(
                        "embedding token id out of vocab range",
                    ));
                }
                out.push(idx);
            }
            Ok(out)
        }
        synop_dtype::ScalarDType::I32 => {
            let raw = ids.as_host_bytes()?;
            let n = ids.numel();
            if raw.len() < n * 4 {
                return Err(ComputeError::InvalidArgument("I32 token buffer truncated"));
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let v = i32::from_ne_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                if v < 0 || (v as usize) >= vocab {
                    return Err(ComputeError::InvalidArgument(
                        "embedding I32 token id negative or out of vocab range",
                    ));
                }
                out.push(v as usize);
            }
            Ok(out)
        }
        synop_dtype::ScalarDType::I64 => {
            let raw = ids.as_host_bytes()?;
            let n = ids.numel();
            if raw.len() < n * 8 {
                return Err(ComputeError::InvalidArgument("I64 token buffer truncated"));
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let v = i64::from_ne_bytes([
                    raw[i * 8],
                    raw[i * 8 + 1],
                    raw[i * 8 + 2],
                    raw[i * 8 + 3],
                    raw[i * 8 + 4],
                    raw[i * 8 + 5],
                    raw[i * 8 + 6],
                    raw[i * 8 + 7],
                ]);
                if v < 0 || (v as usize) >= vocab {
                    return Err(ComputeError::InvalidArgument(
                        "embedding I64 token id negative or out of vocab range",
                    ));
                }
                out.push(v as usize);
            }
            Ok(out)
        }
        _ => Err(ComputeError::InvalidArgument(
            "embedding ids must be U32, I32, or I64",
        )),
    }
}

/// Embedding lookup: `table[V, D]`, `ids[N] (U32/I32/I64)` -> `out[N, D]`.
pub fn cpu_embedding_f32(
    cpu: &CpuDevice,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let vocab = table.dims()[0];
    let d = table.dims()[1];
    let n = ids.numel();
    let ts = table.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;

    if ids.dtype() == synop_dtype::ScalarDType::U32 {
        let id_s = ids.as_host_u32()?;
        cpu.pool()
            .parallel_for_chunks_mut(&mut ys[..n * d], d, 16, |i, dst_row| {
                let tok = id_s[i] as usize;
                dst_row.copy_from_slice(&ts[tok * d..(tok + 1) * d]);
            });
        return Ok(());
    }
    let decoded = decode_host_token_indices(ids, vocab)?;
    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..n * d], d, 16, |i, dst_row| {
            let tok = decoded[i];
            dst_row.copy_from_slice(&ts[tok * d..(tok + 1) * d]);
        });
    Ok(())
}

/// Embedding Backward scatter-add: `dout[N, D]`, `ids[N] (U32/I32/I64)` -> `dtable[V, D]`.
pub fn cpu_embedding_bwd_f32(
    _cpu: &CpuDevice,
    dout: &DenseTensor,
    ids: &DenseTensor,
    dtable: &mut DenseTensor,
) -> ComputeResult<()> {
    let vocab = dtable.dims()[0];
    let d = dtable.dims()[1];
    let n = ids.numel();
    let gs = dout.as_host_f32()?;
    let dt = dtable.as_host_f32_mut()?;
    dt.fill(0.0f32);
    if ids.dtype() == synop_dtype::ScalarDType::U32 {
        let id_s = ids.as_host_u32()?;
        for i in 0..n {
            let tok = id_s[i] as usize;
            let dst = &mut dt[tok * d..(tok + 1) * d];
            let src = &gs[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] += src[j];
            }
        }
        return Ok(());
    }
    let decoded = decode_host_token_indices(ids, vocab)?;
    for i in 0..n {
        let tok = decoded[i];
        let dst = &mut dt[tok * d..(tok + 1) * d];
        let src = &gs[i * d..(i + 1) * d];
        for j in 0..d {
            dst[j] += src[j];
        }
    }
    Ok(())
}

/// In-place KV-Cache append: writes `new_kv[B, H_kv, S_new, D]` into `cache[B, H_kv, MaxSeq, D]` at `pos_offset`.
pub fn cpu_kv_cache_update_f32(
    _cpu: &CpuDevice,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let nd = new_kv.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let s_new = nd[2];
    if pos_offset + s_new > max_s {
        return Err(ComputeError::InvalidArgument("KV cache overflow"));
    }
    let src = new_kv.as_host_f32()?;
    let dst = cache.as_host_f32_mut()?;
    for bi in 0..b {
        for hi in 0..h_kv {
            let bh = bi * h_kv + hi;
            let dst_off = (bh * max_s + pos_offset) * d;
            let src_off = (bh * s_new) * d;
            dst[dst_off..dst_off + s_new * d].copy_from_slice(&src[src_off..src_off + s_new * d]);
        }
    }
    Ok(())
}

/// Extracts contiguous prefix `[B, H_kv, valid_len, D]` from `cache[B, H_kv, MaxSeq, D]`.
pub fn cpu_kv_cache_slice_f32(
    _cpu: &CpuDevice,
    cache: &DenseTensor,
    valid_len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let src = cache.as_host_f32()?;
    let dst = out.as_host_f32_mut()?;
    for bi in 0..b {
        for hi in 0..h_kv {
            let bh = bi * h_kv + hi;
            let src_off = (bh * max_s) * d;
            let dst_off = (bh * valid_len) * d;
            dst[dst_off..dst_off + valid_len * d]
                .copy_from_slice(&src[src_off..src_off + valid_len * d]);
        }
    }
    Ok(())
}

/// Fills an F32 tensor with zeros on CPU.
pub fn cpu_zero_f32(_cpu: &CpuDevice, dst: &mut DenseTensor) -> ComputeResult<()> {
    dst.as_host_f32_mut()?.fill(0.0f32);
    Ok(())
}

/// Scales an F32 tensor in-place (`dst[i] *= scale`) on CPU.
pub fn cpu_scale_inplace_f32(
    cpu: &CpuDevice,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    let n = dst.numel();
    let ds = dst.as_host_f32_mut()?;
    cpu.pool()
        .parallel_for_slice_mut(&mut ds[..n], 4096, |_i0, chunk| {
            for v in chunk.iter_mut() {
                *v *= scale;
            }
        });
    Ok(())
}

/// In-place elementwise addition (`dst[i] += src[i]`) on CPU with zero temporary allocation.
pub fn cpu_add_inplace_f32(
    cpu: &CpuDevice,
    dst: &mut DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<()> {
    let n = dst.numel();
    if src.numel() != n {
        return Err(ComputeError::InvalidArgument("cpu_add_inplace_f32: numel mismatch"));
    }
    let ss = src.as_host_f32()?;
    let ds = dst.as_host_f32_mut()?;
    cpu.pool()
        .parallel_for_slice_mut(&mut ds[..n], 4096, |i0, chunk| {
            let s_chunk = &ss[i0..i0 + chunk.len()];
            for (d, &s) in chunk.iter_mut().zip(s_chunk.iter()) {
                *d += s;
            }
        });
    Ok(())
}

/// Computes exact FP64-accumulated sum of squares (`sum(x[i]^2)`) on CPU.
pub fn cpu_l2_norm_sq_f32(_cpu: &CpuDevice, x: &DenseTensor) -> ComputeResult<f64> {
    let xs = x.as_host_f32()?;
    let mut sum = 0.0f64;
    for &v in xs {
        let vf = v as f64;
        sum += vf * vf;
    }
    Ok(sum)
}

/// Multi-core AVX2+FMA Weight-Only GGUF `Q4_0` Linear: `x[..., K] @ W_q4[N, K]^T -> y[..., N]`.
pub fn cpu_quantized_linear_q4_0(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &crate::tensor::QuantizedTensorQ4_0,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = w.in_features();
    let n = w.out_features();
    let m_rows = x.numel() / k;
    let xs = x.as_host_f32()?;
    let wb = w.as_host_bytes()?;
    let ys = out.as_host_f32_mut()?;
    for r in 0..m_rows {
        let x_row = &xs[r * k..(r + 1) * k];
        let y_row = &mut ys[r * n..(r + 1) * n];
        cpu.gemv_q4_0_f32_parallel(n, k, wb, x_row, y_row);
    }
    Ok(())
}
