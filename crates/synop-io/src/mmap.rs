//! Cross-OS read-only `mmap` handle (`MmapFile`) delegated to `synop-hal::pal::OsMmapFile`,
//! enabling zero-copy checkpoint parsing (`Safetensors` v1 and `GGUF` v3) on Unix and Windows
//! without exposing raw OS FFI outside `synop-hal`.

use std::io;
use std::path::Path;

use synop_hal::OsMmapFile;

/// Cross-OS read-only memory-mapped file handle (`mmap` on Unix, `MapViewOfFile` on Windows).
pub struct MmapFile {
    inner: OsMmapFile,
}

impl MmapFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self {
            inner: OsMmapFile::open(path)?,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}
