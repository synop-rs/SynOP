/* Pure ISO C99 ABI subheader for SynOP Layer 2 Checkpoint & Data I/O
 * (`synop-io`, 29/29 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_IO_H_
#define SYNOP_C_IO_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopSafetensorsBundleHandle SynopSafetensorsBundleHandle;
typedef struct SynopGgufWriterHandle SynopGgufWriterHandle;
typedef struct SynopGgufFileHandle SynopGgufFileHandle;
typedef struct SynopMmapFileHandle SynopMmapFileHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/io.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopGgmlConstants {
    uint32_t f32;
    uint32_t f16;
    uint32_t bf16;
    uint32_t q4_0;
    uint32_t q8_0;
    uint32_t q4_k;
    uint32_t q5_k;
    uint32_t q6_k;
    uint32_t iq2_xxs;
} SynopGgmlConstants;
SYNOP_STATIC_ASSERT(sizeof(SynopGgmlConstants) == 36, "SynopGgmlConstants size");

typedef struct SynopGgufTensorInfo {
    uint64_t dims[8];
    uint64_t offset;
    uint64_t byte_len;
    uint32_t rank;
    uint32_t ggml_type;
    uint8_t has_storage_format;
    uint8_t _pad0[7];
    char name[128];
    char storage_format[64];
} SynopGgufTensorInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGgufTensorInfo) == 288, "SynopGgufTensorInfo size");

typedef struct SynopIoFormatCatalog {
    uint32_t ggml_type_f32;
    uint32_t ggml_type_f16;
    uint32_t ggml_type_bf16;
    uint32_t ggml_type_q4_0;
    uint32_t ggml_type_q8_0;
    uint32_t ggml_type_q4_k;
    uint32_t ggml_type_q5_k;
    uint32_t ggml_type_q6_k;
    uint32_t ggml_type_iq2_xxs;
    uint32_t gguf_tensor_info_bytes;
    uint32_t gguf_meta_value_bytes;
    uint32_t dataloader_config_bytes;
    uint32_t sampler_kind_bytes;
    uint32_t mmap_file_bytes;
    uint32_t pub_use_symbol_count;
} SynopIoFormatCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopIoFormatCatalog) == 60, "SynopIoFormatCatalog size");

/* 1. Safetensors v1 */
SynopStatus synop_io_serialize_safetensors(
    const char* const* names,
    const SynopTensorHandle* const* tensors,
    size_t count,
    const char* const* meta_keys,
    const char* const* meta_vals,
    size_t meta_count,
    uint8_t* out_bytes,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_io_deserialize_safetensors(
    const uint8_t* data,
    size_t len,
    SynopSafetensorsBundleHandle** out_bundle
);
SynopStatus synop_io_save_safetensors(
    const char* path_cstr,
    const char* const* names,
    const SynopTensorHandle* const* tensors,
    size_t count,
    const char* const* meta_keys,
    const char* const* meta_vals,
    size_t meta_count
);
SynopStatus synop_io_load_safetensors(
    const char* path_cstr,
    SynopSafetensorsBundleHandle** out_bundle
);
void synop_io_bundle_free(SynopSafetensorsBundleHandle* handle);
SynopStatus synop_io_bundle_len(
    const SynopSafetensorsBundleHandle* handle,
    size_t* out_len
);
SynopStatus synop_io_bundle_key_at(
    const SynopSafetensorsBundleHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_io_bundle_get_tensor(
    const SynopSafetensorsBundleHandle* handle,
    const char* name_cstr,
    SynopTensorHandle** out_handle
);

/* 2. GGUF v3 */
SynopStatus synop_io_ggml_constants(SynopGgmlConstants* out);
SynopStatus synop_io_ggml_type_to_storage_format(
    uint32_t ggml_type,
    char* out_buf,
    size_t cap,
    size_t* out_len,
    bool* out_found
);
SynopStatus synop_io_ggml_tensor_byte_len(
    uint32_t ggml_type,
    uint64_t numel,
    uint64_t* out_byte_len,
    bool* out_found
);

SynopStatus synop_io_gguf_writer_new(SynopGgufWriterHandle** out_handle);
void synop_io_gguf_writer_free(SynopGgufWriterHandle* handle);
SynopStatus synop_io_gguf_writer_add_meta_str(
    SynopGgufWriterHandle* handle,
    const char* key_cstr,
    const char* val_cstr
);
SynopStatus synop_io_gguf_writer_add_meta_u32(
    SynopGgufWriterHandle* handle,
    const char* key_cstr,
    uint32_t val
);
SynopStatus synop_io_gguf_writer_add_meta_f32(
    SynopGgufWriterHandle* handle,
    const char* key_cstr,
    float val
);
SynopStatus synop_io_gguf_writer_add_meta_bool(
    SynopGgufWriterHandle* handle,
    const char* key_cstr,
    bool val
);
SynopStatus synop_io_gguf_writer_add_dense_tensor(
    SynopGgufWriterHandle* handle,
    const char* name_cstr,
    const SynopTensorHandle* tensor
);
SynopStatus synop_io_gguf_writer_finish_bytes(
    const SynopGgufWriterHandle* handle,
    uint8_t* out_bytes,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_io_gguf_writer_save(
    const SynopGgufWriterHandle* handle,
    const char* path_cstr
);

SynopStatus synop_io_gguf_file_parse(
    const uint8_t* data,
    size_t len,
    SynopGgufFileHandle** out_handle
);
SynopStatus synop_io_gguf_file_load(
    const char* path_cstr,
    SynopGgufFileHandle** out_handle
);
void synop_io_gguf_file_free(SynopGgufFileHandle* handle);
SynopStatus synop_io_gguf_file_version(
    const SynopGgufFileHandle* handle,
    uint32_t* out_version
);
SynopStatus synop_io_gguf_file_data_section_offset(
    const SynopGgufFileHandle* handle,
    size_t* out_offset
);
SynopStatus synop_io_gguf_file_tensor_count(
    const SynopGgufFileHandle* handle,
    size_t* out_count
);
SynopStatus synop_io_gguf_file_tensor_info_at(
    const SynopGgufFileHandle* handle,
    size_t index,
    SynopGgufTensorInfo* out_info
);
SynopStatus synop_io_gguf_file_tensor_bytes(
    const SynopGgufFileHandle* handle,
    const char* name_cstr,
    uint8_t* out_bytes,
    size_t cap,
    size_t* out_len
);

/* 3. Zero-Copy OS MmapFile */
SynopStatus synop_io_mmap_open(
    const char* path_cstr,
    SynopMmapFileHandle** out_handle
);
void synop_io_mmap_free(SynopMmapFileHandle* handle);
SynopStatus synop_io_mmap_len(
    const SynopMmapFileHandle* handle,
    size_t* out_len
);
SynopStatus synop_io_mmap_is_empty(
    const SynopMmapFileHandle* handle,
    bool* out_empty
);
SynopStatus synop_io_mmap_read_bytes(
    const SynopMmapFileHandle* handle,
    size_t offset,
    size_t length,
    uint8_t* out_bytes,
    size_t cap,
    size_t* out_read_len
);

/* 4. Parallel DataLoader & Samplers */
SynopStatus synop_io_build_sample_indices(
    size_t dataset_len,
    const char* sampler_cstr,
    uint64_t seed,
    uint64_t epoch,
    size_t world_size,
    size_t rank,
    bool shuffle,
    bool drop_last,
    uint32_t* out_indices,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_io_parallel_batch_indices(
    size_t dataset_len,
    size_t batch_size,
    size_t num_workers,
    bool drop_last,
    const char* sampler_cstr,
    uint64_t seed,
    uint64_t epoch,
    uint32_t* out_flat_indices,
    size_t flat_cap,
    size_t* out_flat_len,
    uint32_t* out_batch_offsets,
    size_t offsets_cap,
    size_t* out_num_batches
);

/* 5. Full 29-Symbol Format Catalog */
SynopStatus synop_io_format_catalog(SynopIoFormatCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_IO_H_ */
