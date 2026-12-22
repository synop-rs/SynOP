//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 2 Checkpoint & Data I/O
//! (`synop-io`, 29/29 `pub use` parity).
//!
//! Exposes Safetensors v1, GGUF v3, zero-copy OS `MmapFile`, and multi-worker
//! `ParallelDataLoader` / `SamplerKind` primitives behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs, and
//! 8-byte opaque RAII handles (`SynopSafetensorsBundleHandle`, `SynopGgufWriterHandle`,
//! `SynopGgufFileHandle`, `SynopMmapFileHandle`).

mod types;
mod formats;
mod loader;

pub use types::{
    SynopGgmlConstants, SynopGgufTensorInfo, SynopIoFormatCatalog, SynopSafetensorsBundleHandle,
    SynopGgufWriterHandle, SynopGgufFileHandle, SynopMmapFileHandle,
};
pub use formats::{
    synop_io_serialize_safetensors, synop_io_deserialize_safetensors, synop_io_save_safetensors,
    synop_io_load_safetensors, synop_io_bundle_free, synop_io_bundle_len, synop_io_bundle_key_at,
    synop_io_bundle_get_tensor, synop_io_ggml_constants, synop_io_ggml_type_to_storage_format,
    synop_io_ggml_tensor_byte_len, synop_io_gguf_writer_new, synop_io_gguf_writer_free,
    synop_io_gguf_writer_add_meta_str, synop_io_gguf_writer_add_meta_u32,
    synop_io_gguf_writer_add_meta_f32, synop_io_gguf_writer_add_meta_bool,
    synop_io_gguf_writer_add_dense_tensor, synop_io_gguf_writer_finish_bytes,
    synop_io_gguf_writer_save, synop_io_gguf_file_parse, synop_io_gguf_file_load,
    synop_io_gguf_file_free, synop_io_gguf_file_version, synop_io_gguf_file_data_section_offset,
    synop_io_gguf_file_tensor_count, synop_io_gguf_file_tensor_info_at,
    synop_io_gguf_file_tensor_bytes,
};
pub use loader::{
    synop_io_mmap_open, synop_io_mmap_free, synop_io_mmap_len, synop_io_mmap_is_empty,
    synop_io_mmap_read_bytes, synop_io_build_sample_indices, synop_io_parallel_batch_indices,
    synop_io_format_catalog,
};
