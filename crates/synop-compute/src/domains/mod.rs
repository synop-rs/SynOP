#![forbid(unsafe_code)]

//! L1 Domain-Organized Compute Primitives (`synop-compute::domains`).
//!
//! Cleanly separates domain-specific CUDA NVRTC & CPU compute primitives:
//! - [`snn`]: Neuromorphic SNN ops (`AELIF` AdEx)
//! - [`audio`]: `torchaudio` DSP & Warp-RNNT loss
//! - [`vision`]: `torchvision` & `timm` spatial/detection/window ops
//! - [`rendering`]: 3D Gaussian Splatting, Instant-NGP HashGrid, and NeRF volume rendering

use crate::tensor::ComputeContext;

pub mod audio;
pub mod cuda_src;
pub mod rendering;
pub mod snn;
pub mod vision;

pub use audio::*;
pub use cuda_src::{parallel_for_ctx, parallel_for_range, AUDIO_VISION_3D_CUDA_SRC};
pub use rendering::*;
pub use snn::*;
pub use vision::*;

/// Safe parallel element-range mutation over `data` using scoped OS threads (zero `unsafe`).
pub(super) fn parallel_slice_mut_scoped<T: Send>(
    data: &mut [T],
    grain: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let total = data.len();
    if total == 0 {
        return;
    }
    let g = grain.max(1);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(total.div_ceil(g));
    if threads <= 1 || total <= g {
        f(0, data);
        return;
    }
    let stride = total.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, sub) in data.chunks_mut(stride).enumerate() {
            let start = t * stride;
            s.spawn(move || f_ref(start, sub));
        }
    });
}

/// Safe parallel fixed-size chunk mutation over `data` using scoped OS threads (zero `unsafe`).
pub(super) fn parallel_chunks_mut_scoped<T: Send>(
    data: &mut [T],
    chunk_len: usize,
    min_chunks: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if chunk_len == 0 || data.is_empty() {
        return;
    }
    let n_chunks = data.len() / chunk_len;
    if n_chunks == 0 {
        return;
    }
    let grain = min_chunks.max(1);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_chunks.div_ceil(grain));
    let valid_len = n_chunks * chunk_len;
    if threads <= 1 || n_chunks <= grain {
        for (idx, chunk) in data[..valid_len].chunks_exact_mut(chunk_len).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let chunks_per_thread = n_chunks.div_ceil(threads);
    let elems_per_thread = chunks_per_thread * chunk_len;
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, band) in data[..valid_len].chunks_mut(elems_per_thread).enumerate() {
            let base_idx = t * chunks_per_thread;
            s.spawn(move || {
                for (rel, chunk) in band.chunks_exact_mut(chunk_len).enumerate() {
                    f_ref(base_idx + rel, chunk);
                }
            });
        }
    });
}

/// Safe parallel chunked mutation over `data`, preferring `ctx.cpu_device().pool()` when available.
pub(super) fn parallel_chunks_mut_ctx<T: Send>(
    ctx: &ComputeContext,
    data: &mut [T],
    chunk_len: usize,
    grain_chunks: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if chunk_len == 0 || data.is_empty() {
        return;
    }
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool()
            .parallel_for_chunks_mut(data, chunk_len, grain_chunks.max(1), f);
    } else {
        parallel_chunks_mut_scoped(data, chunk_len, grain_chunks, f);
    }
}

/// Safe parallel two-slice chunked mutation, preferring `ctx.cpu_device().pool()` when available.
pub(super) fn parallel_2_chunks_mut_ctx<T: Send, U: Send>(
    ctx: &ComputeContext,
    a: &mut [T],
    chunk_a: usize,
    b: &mut [U],
    chunk_b: usize,
    grain_chunks: usize,
    f: impl Fn(usize, &mut [T], &mut [U]) + Sync,
) {
    if chunk_a == 0 || chunk_b == 0 {
        return;
    }
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool()
            .parallel_for_2_chunks_mut(a, chunk_a, b, chunk_b, grain_chunks.max(1), f);
    } else {
        parallel_2_bands_mut_scoped(a, chunk_a, b, chunk_b, grain_chunks, |base, ba, bb| {
            for (rel, (ca, cb)) in ba
                .chunks_exact_mut(chunk_a)
                .zip(bb.chunks_exact_mut(chunk_b))
                .enumerate()
            {
                f(base + rel, ca, cb);
            }
        });
    }
}

/// Safe parallel two-slice band mutation using scoped OS threads (each thread receives its own band
/// so per-thread scratch buffers can be reused across chunks within the band).
pub(super) fn parallel_2_bands_mut_scoped<T: Send, U: Send>(
    a: &mut [T],
    chunk_a: usize,
    b: &mut [U],
    chunk_b: usize,
    min_chunks: usize,
    f: impl Fn(usize, &mut [T], &mut [U]) + Sync,
) {
    if chunk_a == 0 || chunk_b == 0 {
        return;
    }
    let n_chunks = (a.len() / chunk_a).min(b.len() / chunk_b);
    if n_chunks == 0 {
        return;
    }
    let grain = min_chunks.max(1);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_chunks.div_ceil(grain));
    let va = n_chunks * chunk_a;
    let vb = n_chunks * chunk_b;
    if threads <= 1 || n_chunks <= grain {
        f(0, &mut a[..va], &mut b[..vb]);
        return;
    }
    let chunks_per_thread = n_chunks.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, (ba, bb)) in a[..va]
            .chunks_mut(chunks_per_thread * chunk_a)
            .zip(b[..vb].chunks_mut(chunks_per_thread * chunk_b))
            .enumerate()
        {
            let base = t * chunks_per_thread;
            s.spawn(move || f_ref(base, ba, bb));
        }
    });
}

/// Safe parallel three-slice chunked mutation, preferring `ctx.cpu_device().pool()` when available.
#[allow(clippy::too_many_arguments)]
pub(super) fn parallel_3_chunks_mut_ctx<T: Send, U: Send, V: Send>(
    ctx: &ComputeContext,
    a: &mut [T],
    chunk_a: usize,
    b: &mut [U],
    chunk_b: usize,
    c: &mut [V],
    chunk_c: usize,
    grain_chunks: usize,
    f: impl Fn(usize, &mut [T], &mut [U], &mut [V]) + Sync,
) {
    if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 {
        return;
    }
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool().parallel_for_3_chunks_mut(
            a,
            chunk_a,
            b,
            chunk_b,
            c,
            chunk_c,
            grain_chunks.max(1),
            f,
        );
        return;
    }
    let n_chunks = (a.len() / chunk_a)
        .min(b.len() / chunk_b)
        .min(c.len() / chunk_c);
    if n_chunks == 0 {
        return;
    }
    let grain = grain_chunks.max(1);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_chunks.div_ceil(grain));
    let va = n_chunks * chunk_a;
    let vb = n_chunks * chunk_b;
    let vc = n_chunks * chunk_c;
    if threads <= 1 || n_chunks <= grain {
        for (idx, ((ca, cb), cc)) in a[..va]
            .chunks_exact_mut(chunk_a)
            .zip(b[..vb].chunks_exact_mut(chunk_b))
            .zip(c[..vc].chunks_exact_mut(chunk_c))
            .enumerate()
        {
            f(idx, ca, cb, cc);
        }
        return;
    }
    let chunks_per_thread = n_chunks.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, ((ba, bb), bc)) in a[..va]
            .chunks_mut(chunks_per_thread * chunk_a)
            .zip(b[..vb].chunks_mut(chunks_per_thread * chunk_b))
            .zip(c[..vc].chunks_mut(chunks_per_thread * chunk_c))
            .enumerate()
        {
            let base = t * chunks_per_thread;
            s.spawn(move || {
                for (rel, ((ca, cb), cc)) in ba
                    .chunks_exact_mut(chunk_a)
                    .zip(bb.chunks_exact_mut(chunk_b))
                    .zip(bc.chunks_exact_mut(chunk_c))
                    .enumerate()
                {
                    f_ref(base + rel, ca, cb, cc);
                }
            });
        }
    });
}

/// Safe parallel four-slice equal-length range mutation honoring `ctx.cpu_device()` thread count.
#[allow(clippy::too_many_arguments)]
pub(super) fn parallel_4_slices_mut_ctx<T: Send, U: Send, V: Send, W: Send>(
    ctx: &ComputeContext,
    a: &mut [T],
    b: &mut [U],
    c: &mut [V],
    d: &mut [W],
    grain: usize,
    f: impl Fn(usize, &mut [T], &mut [U], &mut [V], &mut [W]) + Sync,
) {
    let total = a.len().min(b.len()).min(c.len()).min(d.len());
    if total == 0 {
        return;
    }
    let g = grain.max(1);
    let max_threads = ctx
        .cpu_device()
        .map(|cpu| cpu.pool().num_threads())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        });
    let threads = max_threads.min(total.div_ceil(g));
    if threads <= 1 || total <= g {
        f(0, &mut a[..total], &mut b[..total], &mut c[..total], &mut d[..total]);
        return;
    }
    let stride = total.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, (((sa, sb), sc), sd)) in a[..total]
            .chunks_mut(stride)
            .zip(b[..total].chunks_mut(stride))
            .zip(c[..total].chunks_mut(stride))
            .zip(d[..total].chunks_mut(stride))
            .enumerate()
        {
            let start = t * stride;
            s.spawn(move || f_ref(start, sa, sb, sc, sd));
        }
    });
}

/// Safe parallel four-slice chunked mutation using scoped OS threads (zero `unsafe`).
#[allow(clippy::too_many_arguments)]
pub(super) fn parallel_4_chunks_mut_scoped<T: Send, U: Send, V: Send, W: Send>(
    a: &mut [T],
    chunk_a: usize,
    b: &mut [U],
    chunk_b: usize,
    c: &mut [V],
    chunk_c: usize,
    d: &mut [W],
    chunk_d: usize,
    min_chunks: usize,
    f: impl Fn(usize, &mut [T], &mut [U], &mut [V], &mut [W]) + Sync,
) {
    if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 || chunk_d == 0 {
        return;
    }
    let n_chunks = (a.len() / chunk_a)
        .min(b.len() / chunk_b)
        .min(c.len() / chunk_c)
        .min(d.len() / chunk_d);
    if n_chunks == 0 {
        return;
    }
    let grain = min_chunks.max(1);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_chunks.div_ceil(grain));
    let va = n_chunks * chunk_a;
    let vb = n_chunks * chunk_b;
    let vc = n_chunks * chunk_c;
    let vd = n_chunks * chunk_d;
    if threads <= 1 || n_chunks <= grain {
        for (idx, (((ca, cb), cc), cd)) in a[..va]
            .chunks_exact_mut(chunk_a)
            .zip(b[..vb].chunks_exact_mut(chunk_b))
            .zip(c[..vc].chunks_exact_mut(chunk_c))
            .zip(d[..vd].chunks_exact_mut(chunk_d))
            .enumerate()
        {
            f(idx, ca, cb, cc, cd);
        }
        return;
    }
    let chunks_per_thread = n_chunks.div_ceil(threads);
    let f_ref = &f;
    std::thread::scope(|s| {
        for (t, (((ba, bb), bc), bd)) in a[..va]
            .chunks_mut(chunks_per_thread * chunk_a)
            .zip(b[..vb].chunks_mut(chunks_per_thread * chunk_b))
            .zip(c[..vc].chunks_mut(chunks_per_thread * chunk_c))
            .zip(d[..vd].chunks_mut(chunks_per_thread * chunk_d))
            .enumerate()
        {
            let base = t * chunks_per_thread;
            s.spawn(move || {
                for (rel, (((ca, cb), cc), cd)) in ba
                    .chunks_exact_mut(chunk_a)
                    .zip(bb.chunks_exact_mut(chunk_b))
                    .zip(bc.chunks_exact_mut(chunk_c))
                    .zip(bd.chunks_exact_mut(chunk_d))
                    .enumerate()
                {
                    f_ref(base + rel, ca, cb, cc, cd);
                }
            });
        }
    });
}
