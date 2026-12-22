//! Zero-copy `MmapFile`, parallel `DataLoader`, samplers, and `synop-io` catalog.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;
use synop_compute::DenseTensor;
use synop_io::{
    build_sample_indices as rust_build_sample_indices, DataLoaderConfig, GgufMetaValue,
    GgufTensorInfo, MapDataset, MmapFile, ParallelDataLoader, SamplerKind, VecDataset,
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice_mut, SynopStatus,
    SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

use super::types::{
    SynopIoFormatCatalog, SynopMmapFileHandle, optional_cstr, require_cstr, write_bytes_buf,
};

// ============================================================================
// 3. Zero-Copy OS `MmapFile`
// ============================================================================

/// Opens a file read-only via OS `mmap` (`MAP_PRIVATE | PROT_READ`).
#[no_mangle]
pub extern "C" fn synop_io_mmap_open(
    path_cstr: *const c_char,
    out_handle: *mut *mut SynopMmapFileHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = MmapFile::open(path)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("mmap open failed: {e}")))?;
        *out_slot = SynopMmapFileHandle::into_raw(inner);
        Ok(())
    })
}

/// Unmaps and frees a `SynopMmapFileHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_io_mmap_free(handle: *mut SynopMmapFileHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopMmapFileHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the byte length of a mapped file.
#[no_mangle]
pub extern "C" fn synop_io_mmap_len(
    handle: *const SynopMmapFileHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

/// Queries whether the mapped file has zero length.
#[no_mangle]
pub extern "C" fn synop_io_mmap_is_empty(
    handle: *const SynopMmapFileHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_empty, "out_empty")?;
        *out = h.inner.is_empty();
        Ok(())
    })
}

/// Copies up to `length` bytes starting at `offset` from the mapped file into `out_bytes[0..cap]`.
/// Passing `length == SIZE_MAX` reads through EOF; passing `out_bytes == NULL && cap == 0` queries
/// the slice length in `out_read_len`.
#[no_mangle]
pub extern "C" fn synop_io_mmap_read_bytes(
    handle: *const SynopMmapFileHandle,
    offset: usize,
    length: usize,
    out_bytes: *mut u8,
    cap: usize,
    out_read_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let bytes = h.inner.as_bytes();
        if offset > bytes.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("mmap offset {offset} out of bounds (len={})", bytes.len()),
            ));
        }
        let end = if length == usize::MAX {
            bytes.len()
        } else {
            offset.saturating_add(length).min(bytes.len())
        };
        write_bytes_buf(&bytes[offset..end], out_bytes, cap, out_read_len)
    })
}

// ============================================================================
// 4. Parallel DataLoader & Samplers
// ============================================================================

/// Generates deterministic sample indices for `sequential`, `philox_shuffle`, or `distributed_shard`.
/// Passing `out_indices == NULL && cap == 0` queries the index count in `out_len`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_io_build_sample_indices(
    dataset_len: usize,
    sampler_cstr: *const c_char,
    seed: u64,
    epoch: u64,
    world_size: usize,
    rank: usize,
    shuffle: bool,
    drop_last: bool,
    out_indices: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = optional_cstr(sampler_cstr, "sampler_cstr")?.unwrap_or("sequential");
        let sk = match s.to_ascii_lowercase().as_str() {
            "sequential" => SamplerKind::Sequential,
            "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
            "distributed" | "distributed_shard" => {
                if world_size == 0 || rank >= world_size {
                    return Err((
                        SYNOP_ERR_INVALID_ARG,
                        format!(
                            "invalid distributed shard geometry: rank={rank}, world_size={world_size}"
                        ),
                    ));
                }
                SamplerKind::DistributedShard {
                    world_size,
                    rank,
                    seed,
                    epoch,
                    shuffle,
                    drop_last,
                }
            }
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown sampler '{other}' (expected sequential/philox_shuffle/distributed_shard)"
                    ),
                ))
            }
        };
        let indices = rust_build_sample_indices(dataset_len, sk);
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = indices.len();
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < indices.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {cap} < required {}", indices.len()),
            ));
        }
        for (slot, idx) in dst.iter_mut().zip(indices.into_iter()) {
            *slot = idx as u32;
        }
        Ok(())
    })
}

/// Executes `ParallelDataLoader` over `0..dataset_len` and returns flattened batch indices plus
/// CSR-style `out_batch_offsets[0..num_batches + 1]`.
/// Passing `out_flat_indices == NULL && flat_cap == 0 && out_batch_offsets == NULL && offsets_cap == 0`
/// queries `out_flat_len` and `out_num_batches`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_io_parallel_batch_indices(
    dataset_len: usize,
    batch_size: usize,
    num_workers: usize,
    drop_last: bool,
    sampler_cstr: *const c_char,
    seed: u64,
    epoch: u64,
    out_flat_indices: *mut u32,
    flat_cap: usize,
    out_flat_len: *mut usize,
    out_batch_offsets: *mut u32,
    offsets_cap: usize,
    out_num_batches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = optional_cstr(sampler_cstr, "sampler_cstr")?.unwrap_or("sequential");
        let sk = match s.to_ascii_lowercase().as_str() {
            "sequential" => SamplerKind::Sequential,
            "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown sampler '{other}' (expected sequential/philox_shuffle)"),
                ))
            }
        };
        let ds = Arc::new(VecDataset::new((0..dataset_len).collect::<Vec<usize>>()));
        let cfg = DataLoaderConfig {
            batch_size: batch_size.max(1),
            num_workers: num_workers.max(1),
            prefetch_factor: 2,
            drop_last,
            sampler: sk,
        };
        let loader = ParallelDataLoader::new(ds, |items| items, cfg);
        let mut flat = Vec::new();
        let mut offsets = vec![0u32];
        let mut num_batches = 0usize;
        for batch in loader.iter() {
            for idx in batch {
                flat.push(idx as u32);
            }
            offsets.push(flat.len() as u32);
            num_batches += 1;
        }
        if let Some(ofl) = NonNull::new(out_flat_len) {
            // SAFETY: `ofl` is non-null and writable per C API contract.
            unsafe {
                *ofl.as_ptr() = flat.len();
            }
        }
        if let Some(onb) = NonNull::new(out_num_batches) {
            // SAFETY: `onb` is non-null and writable per C API contract.
            unsafe {
                *onb.as_ptr() = num_batches;
            }
        }
        if out_flat_indices.is_null()
            && flat_cap == 0
            && out_batch_offsets.is_null()
            && offsets_cap == 0
        {
            if out_flat_len.is_null() && out_num_batches.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "all output pointers are null in parallel_batch_indices".to_string(),
                ));
            }
            return Ok(());
        }
        let flat_dst = require_slice_mut(out_flat_indices, flat_cap, "out_flat_indices")?;
        if flat_cap < flat.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_flat_indices capacity {flat_cap} < required {}", flat.len()),
            ));
        }
        flat_dst[..flat.len()].copy_from_slice(&flat);
        if !out_batch_offsets.is_null() || offsets_cap > 0 {
            let off_dst = require_slice_mut(out_batch_offsets, offsets_cap, "out_batch_offsets")?;
            if offsets_cap < offsets.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_batch_offsets capacity {offsets_cap} < required {}",
                        offsets.len()
                    ),
                ));
            }
            off_dst[..offsets.len()].copy_from_slice(&offsets);
        }
        Ok(())
    })
}

// ============================================================================
// 5. Full 29/29 `synop-io` `pub use` Format Catalog & Type Witness
// ============================================================================

/// Live Layer 2 I/O format metadata & compile-time type-coverage witness anchoring all 29
/// `synop-io` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_io_format_catalog(out: *mut SynopIoFormatCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        fn _assert_io_dataset<D: synop_io::Dataset>() {}
        let _assert_ds: fn() = _assert_io_dataset::<VecDataset<f32>>;
        let _save_st: fn(
            String,
            &[(&str, &DenseTensor)],
            &synop_compute::ComputeContext,
        ) -> synop_io::IoResult<()> = synop_io::save_safetensors;
        let _ser_st: fn(
            &[(&str, &DenseTensor)],
            &synop_compute::ComputeContext,
        ) -> synop_io::IoResult<Vec<u8>> = synop_io::serialize_safetensors;
        let _witness: Option<(
            synop_io::IoResult<()>,
            synop_io::ParallelDataLoaderIter<Vec<f32>>,
            MapDataset<VecDataset<f32>, fn(usize, f32) -> f32, f32>,
        )> = None;
        *out_ref = SynopIoFormatCatalog {
            ggml_type_f32: GGML_TYPE_F32,
            ggml_type_f16: GGML_TYPE_F16,
            ggml_type_bf16: GGML_TYPE_BF16,
            ggml_type_q4_0: GGML_TYPE_Q4_0,
            ggml_type_q8_0: GGML_TYPE_Q8_0,
            ggml_type_q4_k: GGML_TYPE_Q4_K,
            ggml_type_q5_k: GGML_TYPE_Q5_K,
            ggml_type_q6_k: GGML_TYPE_Q6_K,
            ggml_type_iq2_xxs: GGML_TYPE_IQ2_XXS,
            gguf_tensor_info_bytes: core::mem::size_of::<GgufTensorInfo>() as u32,
            gguf_meta_value_bytes: core::mem::size_of::<GgufMetaValue>() as u32,
            dataloader_config_bytes: core::mem::size_of::<DataLoaderConfig>() as u32,
            sampler_kind_bytes: core::mem::size_of::<SamplerKind>() as u32,
            mmap_file_bytes: core::mem::size_of::<MmapFile>() as u32,
            pub_use_symbol_count: 29,
        };
        Ok(())
    })
}
