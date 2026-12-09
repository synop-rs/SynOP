//! # `synop-io`
//!
//! SynOP v1.3 Zero-External-Dependency Weight & Checkpoint I/O:
//! - [`safetensors`]: Official HuggingFace `Safetensors` v1 binary serializer & parser (`F32`/`BF16`, CPU/GPU).
//! - [`gguf`]: Official `llama.cpp` `GGUF` v3 binary parser & writer (`F32`/`F16`/`BF16`/`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`).

pub mod data;
pub mod gguf;
pub mod mmap;
pub mod safetensors;

pub use data::{
    build_sample_indices, DataLoaderConfig, Dataset, MapDataset, ParallelDataLoader,
    ParallelDataLoaderIter, SamplerKind, VecDataset,
};

pub use gguf::{
    GgufFile, GgufMetaValue, GgufTensorInfo, GgufWriter, GGML_TYPE_BF16, GGML_TYPE_F16,
    GGML_TYPE_F32, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
pub use mmap::MmapFile;
pub use safetensors::{
    IoError, IoResult, deserialize_safetensors, load_safetensors, save_safetensors,
    serialize_safetensors, serialize_safetensors_with_metadata,
};
