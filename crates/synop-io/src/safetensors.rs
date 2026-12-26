//! Official HuggingFace `Safetensors` v1 binary serializer & parser (zero external crates).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use synop_compute::{ComputeContext, ComputeError, DenseTensor};
use synop_dtype::{F16, ScalarCodec, ScalarDType};

use crate::mmap::MmapFile;

#[derive(Debug)]
pub enum IoError {
    Io(std::io::Error),
    Compute(ComputeError),
    InvalidFormat(String),
}

impl From<std::io::Error> for IoError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<ComputeError> for IoError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(e)
    }
}

impl core::fmt::Display for IoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Compute(e) => write!(f, "compute error: {e}"),
            Self::InvalidFormat(msg) => write!(f, "invalid checkpoint format: {msg}"),
        }
    }
}

impl std::error::Error for IoError {}

pub type IoResult<T> = Result<T, IoError>;

fn dtype_to_st_str(dt: ScalarDType) -> IoResult<&'static str> {
    match dt {
        ScalarDType::F32 => Ok("F32"),
        ScalarDType::F64 => Ok("F64"),
        ScalarDType::BF16 => Ok("BF16"),
        ScalarDType::F16 => Ok("F16"),
        ScalarDType::I64 => Ok("I64"),
        ScalarDType::U64 => Ok("U64"),
        ScalarDType::I32 => Ok("I32"),
        ScalarDType::U32 => Ok("U32"),
        ScalarDType::I16 => Ok("I16"),
        ScalarDType::U16 => Ok("U16"),
        ScalarDType::I8 => Ok("I8"),
        ScalarDType::U8 => Ok("U8"),
        ScalarDType::Bool => Ok("BOOL"),
        ScalarDType::F8E4M3FN | ScalarDType::F8E4M3 => Ok("F8_E4M3"),
        ScalarDType::F8E5M2 => Ok("F8_E5M2"),
        other => Err(IoError::InvalidFormat(format!(
            "unsupported safetensors dtype {other:?}"
        ))),
    }
}

fn st_str_to_dtype(s: &str) -> IoResult<ScalarDType> {
    match s {
        "F32" => Ok(ScalarDType::F32),
        "F64" => Ok(ScalarDType::F64),
        "BF16" => Ok(ScalarDType::BF16),
        "F16" => Ok(ScalarDType::F16),
        "I64" => Ok(ScalarDType::I64),
        "U64" => Ok(ScalarDType::U64),
        "I32" => Ok(ScalarDType::I32),
        "U32" => Ok(ScalarDType::U32),
        "I16" => Ok(ScalarDType::I16),
        "U16" => Ok(ScalarDType::U16),
        "I8" => Ok(ScalarDType::I8),
        "U8" => Ok(ScalarDType::U8),
        "BOOL" => Ok(ScalarDType::Bool),
        "F8_E4M3" => Ok(ScalarDType::F8E4M3FN),
        "F8_E5M2" => Ok(ScalarDType::F8E5M2),
        other => Err(IoError::InvalidFormat(format!(
            "unknown safetensors dtype '{other}'"
        ))),
    }
}

/// Serializes named `DenseTensor`s (`F32`/`BF16`, residing on CPU or GPU) to standard `Safetensors` v1 bytes.
pub fn serialize_safetensors(
    tensors: &[(&str, &DenseTensor)],
    ctx: &ComputeContext,
) -> IoResult<Vec<u8>> {
    serialize_safetensors_with_metadata(tensors, &[], ctx)
}

/// Serializes named `DenseTensor`s with optional HuggingFace `"__metadata__"` key-value pairs.
pub fn serialize_safetensors_with_metadata(
    tensors: &[(&str, &DenseTensor)],
    metadata: &[(&str, &str)],
    ctx: &ComputeContext,
) -> IoResult<Vec<u8>> {
    // Sort by name for deterministic checkpoint output.
    let mut sorted: Vec<(&str, &DenseTensor)> = tensors.to_vec();
    sorted.sort_by_key(|(k, _)| *k);

    let mut payload = Vec::new();
    let mut header = String::from("{");
    let mut wrote_any = false;
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (mi, (mk, mv)) in metadata.iter().enumerate() {
            if mi > 0 {
                header.push(',');
            }
            let _ = write!(header, "\"{mk}\":\"{mv}\"");
        }
        header.push('}');
        wrote_any = true;
    }
    for (name, tensor) in sorted.iter() {
        let dt_str = dtype_to_st_str(tensor.dtype())?;
        let start = payload.len();
        match tensor.dtype() {
            ScalarDType::F32 => {
                let vals = tensor.to_f32_vec(ctx)?;
                for v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
            ScalarDType::BF16 => {
                let vals = tensor.to_bf16_vec(ctx)?;
                for v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
            other => {
                return Err(IoError::InvalidFormat(format!(
                    "serialize_safetensors unsupported dtype {other:?}"
                )));
            }
        }
        let end = payload.len();
        if wrote_any {
            header.push(',');
        }
        wrote_any = true;
        let dims = tensor.dims();
        let rank = tensor.rank();
        let _ = write!(header, "\"{name}\":{{\"dtype\":\"{dt_str}\",\"shape\":[");
        for (d, dim) in dims.iter().take(rank).enumerate() {
            if d > 0 {
                header.push(',');
            }
            let _ = write!(header, "{dim}");
        }
        let _ = write!(header, "],\"data_offsets\":[{start},{end}]}}");
    }
    header.push('}');

    let hbytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hbytes.len() + payload.len());
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(hbytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn save_safetensors(
    path: impl AsRef<Path>,
    tensors: &[(&str, &DenseTensor)],
    ctx: &ComputeContext,
) -> IoResult<()> {
    let bytes = serialize_safetensors(tensors, ctx)?;
    fs::write(path, bytes)?;
    Ok(())
}

// Minimal recursive-descent JSON reader for Safetensors headers (0 external deps).
struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn expect(&mut self, ch: u8) -> IoResult<()> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(IoError::InvalidFormat(format!(
                "JSON expected '{}' at offset {}",
                ch as char, self.pos
            )))
        }
    }
    fn parse_string(&mut self) -> IoResult<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(IoError::InvalidFormat("unterminated escape".into()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => out.push(esc as char),
                }
            } else {
                out.push(b as char);
            }
        }
        Err(IoError::InvalidFormat("unterminated JSON string".into()))
    }
    fn parse_u64(&mut self) -> IoResult<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(IoError::InvalidFormat(format!(
                "expected integer at offset {}",
                self.pos
            )));
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| IoError::InvalidFormat("invalid utf8 int".into()))?;
        s.parse::<u64>()
            .map_err(|_| IoError::InvalidFormat("u64 parse overflow".into()))
    }
    fn parse_u64_array(&mut self) -> IoResult<Vec<u64>> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_u64()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(IoError::InvalidFormat("expected ',' or ']'".into())),
            }
        }
    }
    fn skip_value(&mut self) -> IoResult<()> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(IoError::InvalidFormat("malformed object".into())),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(IoError::InvalidFormat("malformed array".into())),
                    }
                }
            }
            Some(_) => {
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b',' | b'}' | b']')
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(IoError::InvalidFormat("unexpected EOF in JSON".into())),
        }
    }
}

/// Parses `Safetensors` v1 bytes and uploads every tensor onto `ctx`'s target device (CPU or GPU).
pub fn deserialize_safetensors(
    bytes: &[u8],
    ctx: &ComputeContext,
) -> IoResult<HashMap<String, DenseTensor>> {
    if bytes.len() < 8 {
        return Err(IoError::InvalidFormat("safetensors file < 8 bytes".into()));
    }
    let header_len_bytes: [u8; 8] = bytes
        .get(0..8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| IoError::InvalidFormat("safetensors file < 8 bytes".into()))?;
    let header_len = u64::from_le_bytes(header_len_bytes) as usize;
    if 8 + header_len > bytes.len() {
        return Err(IoError::InvalidFormat(
            "safetensors header_len exceeds file size".into(),
        ));
    }
    let header_str = core::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|_| IoError::InvalidFormat("safetensors header is not UTF-8".into()))?;
    let payload = &bytes[8 + header_len..];

    let mut cur = JsonCursor::new(header_str);
    cur.expect(b'{')?;
    let mut out = HashMap::new();
    if cur.peek() == Some(b'}') {
        return Ok(out);
    }
    loop {
        let name = cur.parse_string()?;
        cur.expect(b':')?;
        if name == "__metadata__" {
            cur.skip_value()?;
        } else {
            cur.expect(b'{')?;
            let mut dtype: Option<ScalarDType> = None;
            let mut shape: Option<Vec<i64>> = None;
            let mut offsets: Option<(usize, usize)> = None;
            if cur.peek() != Some(b'}') {
                loop {
                    let field = cur.parse_string()?;
                    cur.expect(b':')?;
                    match field.as_str() {
                        "dtype" => {
                            let ds = cur.parse_string()?;
                            dtype = Some(st_str_to_dtype(&ds)?);
                        }
                        "shape" => {
                            let dims = cur.parse_u64_array()?;
                            shape = Some(dims.into_iter().map(|d| d as i64).collect());
                        }
                        "data_offsets" => {
                            let off = cur.parse_u64_array()?;
                            if off.len() != 2 || off[0] > off[1] {
                                return Err(IoError::InvalidFormat("invalid data_offsets".into()));
                            }
                            offsets = Some((off[0] as usize, off[1] as usize));
                        }
                        _ => cur.skip_value()?,
                    }
                    match cur.peek() {
                        Some(b',') => cur.pos += 1,
                        Some(b'}') => {
                            cur.pos += 1;
                            break;
                        }
                        _ => return Err(IoError::InvalidFormat("malformed tensor entry".into())),
                    }
                }
            } else {
                cur.pos += 1;
            }

            let dt = dtype.ok_or_else(|| IoError::InvalidFormat("missing dtype".into()))?;
            let dims = shape.ok_or_else(|| IoError::InvalidFormat("missing shape".into()))?;
            let (start, end) =
                offsets.ok_or_else(|| IoError::InvalidFormat("missing data_offsets".into()))?;
            if end > payload.len() {
                return Err(IoError::InvalidFormat(
                    "tensor data_offsets exceed payload length".into(),
                ));
            }
            let slice = &payload[start..end];
            let effective_dims: Vec<i64> = if dims.is_empty() { vec![1] } else { dims };
            let tensor = match dt {
                ScalarDType::F32 => {
                    if slice.len() % 4 != 0 {
                        return Err(IoError::InvalidFormat("F32 byte len not multiple of 4".into()));
                    }
                    let mut vals = Vec::with_capacity(slice.len() / 4);
                    for c in slice.chunks_exact(4) {
                        vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    DenseTensor::from_f32_slice(ctx, &effective_dims, &vals)?
                }
                ScalarDType::BF16 => {
                    if slice.len() % 2 != 0 {
                        return Err(IoError::InvalidFormat("BF16 byte len not multiple of 2".into()));
                    }
                    let mut vals = Vec::with_capacity(slice.len() / 2);
                    for c in slice.chunks_exact(2) {
                        vals.push(u16::from_le_bytes([c[0], c[1]]));
                    }
                    DenseTensor::from_bf16_slice(ctx, &effective_dims, &vals)?
                }
                ScalarDType::F16 => {
                    if slice.len() % 2 != 0 {
                        return Err(IoError::InvalidFormat("F16 byte len not multiple of 2".into()));
                    }
                    let mut vals = Vec::with_capacity(slice.len() / 2);
                    for c in slice.chunks_exact(2) {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        vals.push(F16::from_bits(bits).to_f32());
                    }
                    DenseTensor::from_f32_slice(ctx, &effective_dims, &vals)?
                }
                ScalarDType::F64
                | ScalarDType::I64
                | ScalarDType::U64
                | ScalarDType::I32
                | ScalarDType::U32
                | ScalarDType::I16
                | ScalarDType::U16
                | ScalarDType::I8
                | ScalarDType::U8
                | ScalarDType::Bool
                | ScalarDType::F8E4M3FN
                | ScalarDType::F8E5M2 => {
                    let elem_bytes = dt.byte_size();
                    if elem_bytes == 0 || slice.len() % elem_bytes != 0 {
                        return Err(IoError::InvalidFormat(format!(
                            "safetensors byte len not multiple of {elem_bytes} for {dt:?}"
                        )));
                    }
                    DenseTensor::from_raw_bytes(
                        ctx,
                        &effective_dims,
                        synop_dtype::StorageFormat::Dense(dt),
                        slice,
                    )?
                }
                other => {
                    return Err(IoError::InvalidFormat(format!(
                        "load_safetensors unsupported dtype {other:?}"
                    )));
                }
            };
            out.insert(name, tensor);
        }

        match cur.peek() {
            Some(b',') => cur.pos += 1,
            Some(b'}') => break,
            _ => return Err(IoError::InvalidFormat("malformed root safetensors JSON".into())),
        }
    }
    Ok(out)
}

/// Opens a `Safetensors` v1 checkpoint via zero-copy OS `mmap` (`MAP_PRIVATE | PROT_READ`)
/// and uploads tensors directly onto `ctx` (CPU or CUDA GPU) without duplicating the file on heap.
pub fn load_safetensors(
    path: impl AsRef<Path>,
    ctx: &ComputeContext,
) -> IoResult<HashMap<String, DenseTensor>> {
    let mmap = MmapFile::open(path)?;
    deserialize_safetensors(mmap.as_bytes(), ctx)
}
