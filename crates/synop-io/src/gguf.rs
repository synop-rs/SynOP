//! Official `llama.cpp` **GGUF v3** binary parser & writer (zero external crates),
//! mapping GGML tensor types directly to `synop-dtype` (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`).

use std::collections::HashMap;

use synop_dtype::{QuantScheme, ScalarDType, StorageFormat};

use crate::safetensors::{IoError, IoResult};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION_3: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

// Upstream ggml_type numeric tags.
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_BF16: u32 = 30;

// GGUF metadata value type tags.
const GGUF_VAL_UINT8: u32 = 0;
const GGUF_VAL_INT8: u32 = 1;
const GGUF_VAL_UINT16: u32 = 2;
const GGUF_VAL_INT16: u32 = 3;
const GGUF_VAL_UINT32: u32 = 4;
const GGUF_VAL_INT32: u32 = 5;
const GGUF_VAL_FLOAT32: u32 = 6;
const GGUF_VAL_BOOL: u32 = 7;
const GGUF_VAL_STRING: u32 = 8;
const GGUF_VAL_ARRAY: u32 = 9;
const GGUF_VAL_UINT64: u32 = 10;
const GGUF_VAL_INT64: u32 = 11;
const GGUF_VAL_FLOAT64: u32 = 12;

#[derive(Clone, Debug, PartialEq)]
pub enum GgufMetaValue {
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    Bool(bool),
    String(String),
    OtherSkipped,
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub storage_format: Option<StorageFormat>,
    pub offset: u64,
    pub byte_len: usize,
}

/// Parsed zero-copy GGUF v3 file view.
pub struct GgufFile<'a> {
    pub version: u32,
    pub metadata: HashMap<String, GgufMetaValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub data_section_offset: usize,
    raw: &'a [u8],
}

pub fn ggml_type_to_storage_format(ggml_type: u32) -> Option<StorageFormat> {
    match ggml_type {
        GGML_TYPE_F32 => Some(StorageFormat::Dense(ScalarDType::F32)),
        GGML_TYPE_F16 => Some(StorageFormat::Dense(ScalarDType::F16)),
        GGML_TYPE_BF16 => Some(StorageFormat::Dense(ScalarDType::BF16)),
        GGML_TYPE_Q4_0 => Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ4_0)),
        GGML_TYPE_Q8_0 => Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ8_0)),
        GGML_TYPE_Q4_K => Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ4_K)),
        GGML_TYPE_Q5_K => Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ5_K)),
        GGML_TYPE_Q6_K => Some(StorageFormat::BlockQuantized(QuantScheme::GgufQ6_K)),
        GGML_TYPE_IQ2_XXS => Some(StorageFormat::BlockQuantized(QuantScheme::GgufIq2Xxs)),
        _ => None,
    }
}

pub fn ggml_tensor_byte_len(ggml_type: u32, numel: u64) -> Option<usize> {
    match ggml_type {
        GGML_TYPE_F32 => Some((numel * 4) as usize),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Some((numel * 2) as usize),
        GGML_TYPE_Q4_0 => Some((numel.div_ceil(32) * 18) as usize),
        GGML_TYPE_Q8_0 => Some((numel.div_ceil(32) * 34) as usize),
        GGML_TYPE_Q4_K => Some((numel.div_ceil(256) * 144) as usize),
        GGML_TYPE_Q5_K => Some((numel.div_ceil(256) * 176) as usize),
        GGML_TYPE_Q6_K => Some((numel.div_ceil(256) * 210) as usize),
        GGML_TYPE_IQ2_XXS => Some((numel.div_ceil(256) * 66) as usize),
        _ => None,
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> IoResult<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(IoError::InvalidFormat("GGUF unexpected EOF".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> IoResult<u32> {
        let arr: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| IoError::InvalidFormat("GGUF unexpected EOF reading u32".into()))?;
        Ok(u32::from_le_bytes(arr))
    }
    fn i32(&mut self) -> IoResult<i32> {
        let arr: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| IoError::InvalidFormat("GGUF unexpected EOF reading i32".into()))?;
        Ok(i32::from_le_bytes(arr))
    }
    fn u64(&mut self) -> IoResult<u64> {
        let arr: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| IoError::InvalidFormat("GGUF unexpected EOF reading u64".into()))?;
        Ok(u64::from_le_bytes(arr))
    }
    fn f32(&mut self) -> IoResult<f32> {
        let arr: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| IoError::InvalidFormat("GGUF unexpected EOF reading f32".into()))?;
        Ok(f32::from_le_bytes(arr))
    }
    fn string(&mut self) -> IoResult<String> {
        let len = self.u64()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|_| IoError::InvalidFormat("GGUF invalid UTF-8 string".into()))
    }
    fn read_value(&mut self, vtype: u32) -> IoResult<GgufMetaValue> {
        match vtype {
            GGUF_VAL_UINT8 | GGUF_VAL_INT8 => {
                let _ = self.take(1)?;
                Ok(GgufMetaValue::OtherSkipped)
            }
            GGUF_VAL_UINT16 | GGUF_VAL_INT16 => {
                let _ = self.take(2)?;
                Ok(GgufMetaValue::OtherSkipped)
            }
            GGUF_VAL_UINT32 => Ok(GgufMetaValue::U32(self.u32()?)),
            GGUF_VAL_INT32 => Ok(GgufMetaValue::I32(self.i32()?)),
            GGUF_VAL_FLOAT32 => Ok(GgufMetaValue::F32(self.f32()?)),
            GGUF_VAL_BOOL => Ok(GgufMetaValue::Bool(self.take(1)?[0] != 0)),
            GGUF_VAL_STRING => Ok(GgufMetaValue::String(self.string()?)),
            GGUF_VAL_UINT64 => Ok(GgufMetaValue::U64(self.u64()?)),
            GGUF_VAL_INT64 | GGUF_VAL_FLOAT64 => {
                let _ = self.take(8)?;
                Ok(GgufMetaValue::OtherSkipped)
            }
            GGUF_VAL_ARRAY => {
                let elem_type = self.u32()?;
                let count = self.u64()?;
                for _ in 0..count {
                    let _ = self.read_value(elem_type)?;
                }
                Ok(GgufMetaValue::OtherSkipped)
            }
            other => Err(IoError::InvalidFormat(format!(
                "unknown GGUF metadata type {other}"
            ))),
        }
    }
}

impl<'a> GgufFile<'a> {
    pub fn parse(raw: &'a [u8]) -> IoResult<Self> {
        let mut r = BinReader { data: raw, pos: 0 };
        if r.take(4)? != GGUF_MAGIC {
            return Err(IoError::InvalidFormat("invalid GGUF magic".into()));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(IoError::InvalidFormat(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.string()?;
            let vtype = r.u32()?;
            let val = r.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufMetaValue::U32(a)) if *a > 0 => *a as usize,
            _ => GGUF_DEFAULT_ALIGNMENT,
        };

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut numel: u64 = 1;
            for _ in 0..n_dims {
                let d = r.u64()?;
                numel = numel.saturating_mul(d);
                dims.push(d);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let byte_len = ggml_tensor_byte_len(ggml_type, numel).unwrap_or(0);
            tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                storage_format: ggml_type_to_storage_format(ggml_type),
                offset,
                byte_len,
            });
        }

        let data_section_offset = r.pos.div_ceil(alignment) * alignment;
        if data_section_offset > raw.len() {
            return Err(IoError::InvalidFormat(
                "GGUF data section offset exceeds file size".into(),
            ));
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            data_section_offset,
            raw,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&'a [u8]> {
        let info = self.tensors.iter().find(|t| t.name == name)?;
        let start = self.data_section_offset + (info.offset as usize);
        let end = start + info.byte_len;
        self.raw.get(start..end)
    }
}

/// Minimal GGUF v3 binary writer for exporting quantized (`Q4_0`, `Q4_K`) and dense (`F32`, `BF16`) weights.
pub struct GgufWriter {
    kvs: Vec<(String, GgufMetaValue)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_meta_str(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.kvs.push((key.into(), GgufMetaValue::String(val.into())));
    }

    pub fn add_meta_u32(&mut self, key: impl Into<String>, val: u32) {
        self.kvs.push((key.into(), GgufMetaValue::U32(val)));
    }

    pub fn add_meta_f32(&mut self, key: impl Into<String>, val: f32) {
        self.kvs.push((key.into(), GgufMetaValue::F32(val)));
    }

    pub fn add_meta_bool(&mut self, key: impl Into<String>, val: bool) {
        self.kvs.push((key.into(), GgufMetaValue::Bool(val)));
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> IoResult<()> {
        let bytes = self.finish_bytes();
        std::fs::write(path, bytes)?;
        Ok(())
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: u32,
        data: Vec<u8>,
    ) {
        self.tensors.push((name.into(), dims, ggml_type, data));
    }

    pub fn finish_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            match v {
                GgufMetaValue::String(s) => {
                    out.extend_from_slice(&GGUF_VAL_STRING.to_le_bytes());
                    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
                GgufMetaValue::U32(x) => {
                    out.extend_from_slice(&GGUF_VAL_UINT32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaValue::I32(x) => {
                    out.extend_from_slice(&GGUF_VAL_INT32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaValue::U64(x) => {
                    out.extend_from_slice(&GGUF_VAL_UINT64.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaValue::F32(x) => {
                    out.extend_from_slice(&GGUF_VAL_FLOAT32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufMetaValue::Bool(b) => {
                    out.extend_from_slice(&GGUF_VAL_BOOL.to_le_bytes());
                    out.push(if *b { 1 } else { 0 });
                }
                GgufMetaValue::OtherSkipped => {}
            }
        }

        // Compute 32B-aligned relative offsets inside the data section.
        let mut rel_offset = 0usize;
        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            rel_offset = rel_offset.div_ceil(GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT;
            rel_offsets.push(rel_offset);
            rel_offset += data.len();
        }

        for ((name, dims, ggml_type, _), &off) in self.tensors.iter().zip(rel_offsets.iter()) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
        }

        let data_start = out.len().div_ceil(GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT;
        out.resize(data_start, 0u8);
        for ((_, _, _, data), &off) in self.tensors.iter().zip(rel_offsets.iter()) {
            let target = data_start + off;
            if out.len() < target {
                out.resize(target, 0u8);
            }
            out.extend_from_slice(data);
        }
        out
    }
}
