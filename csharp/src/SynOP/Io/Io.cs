using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Io
{
    // ========================================================================
    // Managed Immutable Value Structs Mirroring Layer 2 `synop-io` PODs
    // ========================================================================

    /// <summary>Zero-GC managed snapshot of `SynopGgmlConstants` (36B C99 POD).</summary>
    public readonly struct GgmlConstants
    {
        public readonly uint F32;
        public readonly uint F16;
        public readonly uint Bf16;
        public readonly uint Q4_0;
        public readonly uint Q8_0;
        public readonly uint Q4K;
        public readonly uint Q5K;
        public readonly uint Q6K;
        public readonly uint Iq2Xxs;

        internal GgmlConstants(SynopGgmlConstantsNative raw)
        {
            F32 = raw.F32;
            F16 = raw.F16;
            Bf16 = raw.Bf16;
            Q4_0 = raw.Q4_0;
            Q8_0 = raw.Q8_0;
            Q4K = raw.Q4K;
            Q5K = raw.Q5K;
            Q6K = raw.Q6K;
            Iq2Xxs = raw.Iq2Xxs;
        }
    }

    /// <summary>Managed snapshot of `SynopGgufTensorInfo` (288B C99 POD).</summary>
    public readonly struct GgufTensorInfo
    {
        public readonly ulong[] Dims;
        public readonly ulong Offset;
        public readonly ulong ByteLen;
        public readonly uint Rank;
        public readonly uint GgmlType;
        public readonly bool HasStorageFormat;
        public readonly string Name;
        public readonly string StorageFormat;

        internal unsafe GgufTensorInfo(SynopGgufTensorInfoNative* raw)
        {
            uint rank = raw->Rank <= 8u ? raw->Rank : 8u;
            Rank = rank;
            ulong[] dims = new ulong[rank];
            for (int i = 0; i < (int)rank; i++)
            {
                dims[i] = raw->Dims[i];
            }
            Dims = dims;
            Offset = raw->Offset;
            ByteLen = raw->ByteLen;
            GgmlType = raw->GgmlType;
            HasStorageFormat = raw->HasStorageFormat != 0;
            Name = NativeMethodsFoundation.DecodeFixedUtf8(raw->Name, 128);
            StorageFormat = NativeMethodsFoundation.DecodeFixedUtf8(raw->StorageFormat, 64);
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopIoFormatCatalog` (60B C99 POD).</summary>
    public readonly struct IoFormatCatalog
    {
        public readonly uint GgmlTypeF32;
        public readonly uint GgmlTypeF16;
        public readonly uint GgmlTypeBf16;
        public readonly uint GgmlTypeQ4_0;
        public readonly uint GgmlTypeQ8_0;
        public readonly uint GgmlTypeQ4K;
        public readonly uint GgmlTypeQ5K;
        public readonly uint GgmlTypeQ6K;
        public readonly uint GgmlTypeIq2Xxs;
        public readonly uint GgufTensorInfoBytes;
        public readonly uint GgufMetaValueBytes;
        public readonly uint DataloaderConfigBytes;
        public readonly uint SamplerKindBytes;
        public readonly uint MmapFileBytes;
        public readonly uint PubUseSymbolCount;

        internal IoFormatCatalog(SynopIoFormatCatalogNative raw)
        {
            GgmlTypeF32 = raw.GgmlTypeF32;
            GgmlTypeF16 = raw.GgmlTypeF16;
            GgmlTypeBf16 = raw.GgmlTypeBf16;
            GgmlTypeQ4_0 = raw.GgmlTypeQ4_0;
            GgmlTypeQ8_0 = raw.GgmlTypeQ8_0;
            GgmlTypeQ4K = raw.GgmlTypeQ4K;
            GgmlTypeQ5K = raw.GgmlTypeQ5K;
            GgmlTypeQ6K = raw.GgmlTypeQ6K;
            GgmlTypeIq2Xxs = raw.GgmlTypeIq2Xxs;
            GgufTensorInfoBytes = raw.GgufTensorInfoBytes;
            GgufMetaValueBytes = raw.GgufMetaValueBytes;
            DataloaderConfigBytes = raw.DataloaderConfigBytes;
            SamplerKindBytes = raw.SamplerKindBytes;
            MmapFileBytes = raw.MmapFileBytes;
            PubUseSymbolCount = raw.PubUseSymbolCount;
        }
    }

    // ========================================================================
    // Internal IL2CPP-Safe UTF-8 String Array Pinner (`const char* const*`)
    // ========================================================================

    internal static class IoUtf8PinHelper
    {
        internal static bool TryPinStrings(
            ReadOnlySpan<string> values,
            string paramName,
            out GCHandle[] handles,
            out IntPtr[] pointers,
            out SynopError error)
        {
            int n = values.Length;
            if (n == 0)
            {
                handles = Array.Empty<GCHandle>();
                pointers = Array.Empty<IntPtr>();
                error = default;
                return true;
            }

            handles = new GCHandle[n];
            pointers = new IntPtr[n];
            int allocated = 0;
            try
            {
                for (int i = 0; i < n; i++)
                {
                    string s = values[i];
                    if (s == null)
                    {
                        FreeAll(handles, allocated);
                        handles = Array.Empty<GCHandle>();
                        pointers = Array.Empty<IntPtr>();
                        error = new SynopError(SynopStatus.ErrNullPointer, paramName + " element is null");
                        return false;
                    }

                    int byteCount = Encoding.UTF8.GetByteCount(s);
                    byte[] utf8 = new byte[byteCount + 1];
                    if (byteCount > 0)
                    {
                        Encoding.UTF8.GetBytes(s, 0, s.Length, utf8, 0);
                    }
                    utf8[byteCount] = 0;

                    GCHandle h = GCHandle.Alloc(utf8, GCHandleType.Pinned);
                    handles[allocated] = h;
                    pointers[i] = h.AddrOfPinnedObject();
                    allocated++;
                }

                error = default;
                return true;
            }
            catch
            {
                FreeAll(handles, allocated);
                throw;
            }
        }

        internal static void FreeAll(GCHandle[] handles, int count)
        {
            for (int i = 0; i < count; i++)
            {
                if (handles[i].IsAllocated)
                {
                    handles[i].Free();
                }
            }
        }
    }

    // ========================================================================
    // 1. Safetensors v1 Deterministic IDisposable Handle (`SafetensorsBundle`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopSafetensorsBundleHandle`.</summary>
    public sealed class SafetensorsBundle : IDisposable
    {
        private IntPtr _handle;

        internal SafetensorsBundle(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~SafetensorsBundle()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsIo.synop_io_bundle_free(h);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint n = 0;
            uint st = NativeMethodsIo.synop_io_bundle_len(_handle, &n);
            return st == 0u
                ? SynopResult<nuint>.Ok(n)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<string> KeyAt(nuint index)
        {
            nuint keyLen = 0;
            uint st = NativeMethodsIo.synop_io_bundle_key_at(_handle, index, null, 0, &keyLen);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }

            int cap = checked((int)keyLen + 1);
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            fixed (byte* pBuf = buf)
            {
                st = NativeMethodsIo.synop_io_bundle_key_at(_handle, index, pBuf, (nuint)cap, &keyLen);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
                string key = keyLen > 0
                    ? Encoding.UTF8.GetString(pBuf, checked((int)keyLen))
                    : string.Empty;
                return SynopResult<string>.Ok(key);
            }
        }

        public SynopResult<string[]> Keys()
        {
            SynopResult<nuint> nRes = Len();
            if (nRes.IsErr)
            {
                return SynopResult<string[]>.Err(nRes.Error);
            }
            int count = checked((int)nRes.Value);
            string[] keys = new string[count];
            for (int i = 0; i < count; i++)
            {
                SynopResult<string> kRes = KeyAt((nuint)i);
                if (kRes.IsErr)
                {
                    return SynopResult<string[]>.Err(kRes.Error);
                }
                keys[i] = kRes.Value;
            }
            return SynopResult<string[]>.Ok(keys);
        }

        public unsafe SynopResult<Tensor> GetTensor(string name)
        {
            if (name == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "name is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> buf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, buf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pName = buf)
            {
                uint st = NativeMethodsIo.synop_io_bundle_get_tensor(_handle, pName, &raw);
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 2. GGUF v3 Deterministic IDisposable Handles (`GgufWriter`, `GgufFile`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopGgufWriterHandle`.</summary>
    public sealed class GgufWriter : IDisposable
    {
        private IntPtr _handle;

        internal GgufWriter(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GgufWriter()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsIo.synop_io_gguf_writer_free(h);
            }
        }

        public static unsafe SynopResult<GgufWriter> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsIo.synop_io_gguf_writer_new(&raw);
            return st == 0u
                ? SynopResult<GgufWriter>.Ok(new GgufWriter(raw))
                : SynopResult<GgufWriter>.FromLastError(st);
        }

        public unsafe SynopUnitResult AddMetaStr(string key, string value)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            if (value == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "value is null"));
            }

            int kBytes = Encoding.UTF8.GetByteCount(key);
            Span<byte> kBuf = kBytes < 256 ? stackalloc byte[kBytes + 1] : new byte[kBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, kBuf);

            int vBytes = Encoding.UTF8.GetByteCount(value);
            Span<byte> vBuf = vBytes < 256 ? stackalloc byte[vBytes + 1] : new byte[vBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(value, vBuf);

            fixed (byte* pKey = kBuf)
            fixed (byte* pVal = vBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_add_meta_str(_handle, pKey, pVal);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddMetaU32(string key, uint value)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            int kBytes = Encoding.UTF8.GetByteCount(key);
            Span<byte> kBuf = kBytes < 256 ? stackalloc byte[kBytes + 1] : new byte[kBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, kBuf);

            fixed (byte* pKey = kBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_add_meta_u32(_handle, pKey, value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddMetaF32(string key, float value)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            int kBytes = Encoding.UTF8.GetByteCount(key);
            Span<byte> kBuf = kBytes < 256 ? stackalloc byte[kBytes + 1] : new byte[kBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, kBuf);

            fixed (byte* pKey = kBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_add_meta_f32(_handle, pKey, value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddMetaBool(string key, bool value)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            int kBytes = Encoding.UTF8.GetByteCount(key);
            Span<byte> kBuf = kBytes < 256 ? stackalloc byte[kBytes + 1] : new byte[kBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(key, kBuf);

            fixed (byte* pKey = kBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_add_meta_bool(_handle, pKey, value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddDenseTensor(string name, Tensor tensor)
        {
            if (name == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "name is null"));
            }
            if (tensor == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "tensor is null"));
            }
            int nBytes = Encoding.UTF8.GetByteCount(name);
            Span<byte> nBuf = nBytes < 256 ? stackalloc byte[nBytes + 1] : new byte[nBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nBuf);

            fixed (byte* pName = nBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_add_dense_tensor(_handle, pName, tensor.RawHandle);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<byte[]> FinishBytes()
        {
            nuint needed = 0;
            uint st = NativeMethodsIo.synop_io_gguf_writer_finish_bytes(_handle, null, 0, &needed);
            if (st != 0u)
            {
                return SynopResult<byte[]>.FromLastError(st);
            }

            int n = checked((int)needed);
            if (n == 0)
            {
                return SynopResult<byte[]>.Ok(Array.Empty<byte>());
            }

            byte[] bytes = new byte[n];
            fixed (byte* pBytes = bytes)
            {
                st = NativeMethodsIo.synop_io_gguf_writer_finish_bytes(_handle, pBytes, (nuint)n, &needed);
                if (st != 0u)
                {
                    return SynopResult<byte[]>.FromLastError(st);
                }
            }

            int actual = checked((int)needed);
            if (actual != bytes.Length)
            {
                byte[] resized = new byte[actual];
                Array.Copy(bytes, resized, actual);
                bytes = resized;
            }
            return SynopResult<byte[]>.Ok(bytes);
        }

        public unsafe SynopUnitResult Save(string path)
        {
            if (path == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "path is null"));
            }
            int pBytes = Encoding.UTF8.GetByteCount(path);
            Span<byte> pBuf = pBytes < 512 ? stackalloc byte[pBytes + 1] : new byte[pBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pBuf);

            fixed (byte* pPath = pBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_writer_save(_handle, pPath);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopGgufFileHandle`.</summary>
    public sealed class GgufFile : IDisposable
    {
        private IntPtr _handle;

        internal GgufFile(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~GgufFile()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsIo.synop_io_gguf_file_free(h);
            }
        }

        public static unsafe SynopResult<GgufFile> Parse(ReadOnlySpan<byte> data)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pData = data)
            {
                uint st = NativeMethodsIo.synop_io_gguf_file_parse(pData, (nuint)data.Length, &raw);
                return st == 0u
                    ? SynopResult<GgufFile>.Ok(new GgufFile(raw))
                    : SynopResult<GgufFile>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<GgufFile> Load(string path)
        {
            if (path == null)
            {
                return SynopResult<GgufFile>.Err(SynopStatus.ErrNullPointer, "path is null");
            }
            int pBytes = Encoding.UTF8.GetByteCount(path);
            Span<byte> pBuf = pBytes < 512 ? stackalloc byte[pBytes + 1] : new byte[pBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pPath = pBuf)
            {
                uint st = NativeMethodsIo.synop_io_gguf_file_load(pPath, &raw);
                return st == 0u
                    ? SynopResult<GgufFile>.Ok(new GgufFile(raw))
                    : SynopResult<GgufFile>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> Version()
        {
            uint v = 0;
            uint st = NativeMethodsIo.synop_io_gguf_file_version(_handle, &v);
            return st == 0u
                ? SynopResult<uint>.Ok(v)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> DataSectionOffset()
        {
            nuint off = 0;
            uint st = NativeMethodsIo.synop_io_gguf_file_data_section_offset(_handle, &off);
            return st == 0u
                ? SynopResult<nuint>.Ok(off)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> TensorCount()
        {
            nuint count = 0;
            uint st = NativeMethodsIo.synop_io_gguf_file_tensor_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<GgufTensorInfo> TensorInfoAt(nuint index)
        {
            SynopGgufTensorInfoNative raw = default;
            uint st = NativeMethodsIo.synop_io_gguf_file_tensor_info_at(_handle, index, &raw);
            return st == 0u
                ? SynopResult<GgufTensorInfo>.Ok(new GgufTensorInfo(&raw))
                : SynopResult<GgufTensorInfo>.FromLastError(st);
        }

        public unsafe SynopResult<byte[]> TensorBytes(string name)
        {
            if (name == null)
            {
                return SynopResult<byte[]>.Err(SynopStatus.ErrNullPointer, "name is null");
            }
            int nBytes = Encoding.UTF8.GetByteCount(name);
            Span<byte> nBuf = nBytes < 256 ? stackalloc byte[nBytes + 1] : new byte[nBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nBuf);

            fixed (byte* pName = nBuf)
            {
                nuint needed = 0;
                uint st = NativeMethodsIo.synop_io_gguf_file_tensor_bytes(_handle, pName, null, 0, &needed);
                if (st != 0u)
                {
                    return SynopResult<byte[]>.FromLastError(st);
                }

                int n = checked((int)needed);
                if (n == 0)
                {
                    return SynopResult<byte[]>.Ok(Array.Empty<byte>());
                }

                byte[] bytes = new byte[n];
                fixed (byte* pOut = bytes)
                {
                    st = NativeMethodsIo.synop_io_gguf_file_tensor_bytes(_handle, pName, pOut, (nuint)n, &needed);
                    if (st != 0u)
                    {
                        return SynopResult<byte[]>.FromLastError(st);
                    }
                }

                int actual = checked((int)needed);
                if (actual != bytes.Length)
                {
                    byte[] resized = new byte[actual];
                    Array.Copy(bytes, resized, actual);
                    bytes = resized;
                }
                return SynopResult<byte[]>.Ok(bytes);
            }
        }
    }

    // ========================================================================
    // 3. Zero-Copy OS MmapFile Deterministic IDisposable Handle
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopMmapFileHandle`.</summary>
    public sealed class MmapFile : IDisposable
    {
        private IntPtr _handle;

        internal MmapFile(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;

        internal IntPtr RawHandle => _handle;

        internal IntPtr ReleaseRawHandle()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            GC.SuppressFinalize(this);
            return h;
        }

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MmapFile()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsIo.synop_io_mmap_free(h);
            }
        }

        public static unsafe SynopResult<MmapFile> Open(string path)
        {
            if (path == null)
            {
                return SynopResult<MmapFile>.Err(SynopStatus.ErrNullPointer, "path is null");
            }
            int pBytes = Encoding.UTF8.GetByteCount(path);
            Span<byte> pBuf = pBytes < 512 ? stackalloc byte[pBytes + 1] : new byte[pBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pPath = pBuf)
            {
                uint st = NativeMethodsIo.synop_io_mmap_open(pPath, &raw);
                return st == 0u
                    ? SynopResult<MmapFile>.Ok(new MmapFile(raw))
                    : SynopResult<MmapFile>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsIo.synop_io_mmap_len(_handle, &len);
            return st == 0u
                ? SynopResult<nuint>.Ok(len)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsEmpty()
        {
            byte empty = 1;
            uint st = NativeMethodsIo.synop_io_mmap_is_empty(_handle, &empty);
            return st == 0u
                ? SynopResult<bool>.Ok(empty != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<byte[]> ReadBytes(nuint offset = 0, nuint? length = null)
        {
            nuint maxLen = IntPtr.Size == 8 ? unchecked((nuint)ulong.MaxValue) : (nuint)uint.MaxValue;
            nuint effectiveLen = length ?? maxLen;

            nuint needed = 0;
            uint st = NativeMethodsIo.synop_io_mmap_read_bytes(_handle, offset, effectiveLen, null, 0, &needed);
            if (st != 0u)
            {
                return SynopResult<byte[]>.FromLastError(st);
            }

            int n = checked((int)needed);
            if (n == 0)
            {
                return SynopResult<byte[]>.Ok(Array.Empty<byte>());
            }

            byte[] bytes = new byte[n];
            fixed (byte* pOut = bytes)
            {
                st = NativeMethodsIo.synop_io_mmap_read_bytes(
                    _handle,
                    offset,
                    effectiveLen,
                    pOut,
                    (nuint)n,
                    &needed
                );
                if (st != 0u)
                {
                    return SynopResult<byte[]>.FromLastError(st);
                }
            }

            int actual = checked((int)needed);
            if (actual != bytes.Length)
            {
                byte[] resized = new byte[actual];
                Array.Copy(bytes, resized, actual);
                bytes = resized;
            }
            return SynopResult<byte[]>.Ok(bytes);
        }
    }

    // ========================================================================
    // Static Layer 2 Checkpoint & Data I/O Facade (`synop-io` 100.0% Parity)
    // ========================================================================

    /// <summary>
    /// Managed zero-exception facade over SynOP Layer 2 I/O (`synop_c_io.h`):
    /// Safetensors v1, GGUF v3 / GGML helpers, OS MmapFile, Parallel DataLoader samplers,
    /// and the 29-symbol format catalog.
    /// </summary>
    public static class SynopIo
    {
        // ---- 1. Safetensors v1 ----

        public static unsafe SynopResult<byte[]> SerializeSafetensors(
            ReadOnlySpan<string> names,
            ReadOnlySpan<Tensor> tensors,
            ReadOnlySpan<KeyValuePair<string, string>> metadata = default)
        {
            if (names.Length != tensors.Length)
            {
                return SynopResult<byte[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "names and tensors must have equal length"
                );
            }

            int count = names.Length;
            int metaCount = metadata.Length;

            string[] metaKeyStrings = metaCount > 0 ? new string[metaCount] : Array.Empty<string>();
            string[] metaValStrings = metaCount > 0 ? new string[metaCount] : Array.Empty<string>();
            for (int i = 0; i < metaCount; i++)
            {
                metaKeyStrings[i] = metadata[i].Key;
                metaValStrings[i] = metadata[i].Value;
            }

            GCHandle[] nameHandles = Array.Empty<GCHandle>();
            GCHandle[] metaKeyHandles = Array.Empty<GCHandle>();
            GCHandle[] metaValHandles = Array.Empty<GCHandle>();
            try
            {
                if (!IoUtf8PinHelper.TryPinStrings(names, "names", out nameHandles, out IntPtr[] namePtrs, out SynopError err))
                {
                    return SynopResult<byte[]>.Err(err);
                }
                if (!IoUtf8PinHelper.TryPinStrings(metaKeyStrings, "metadata.Key", out metaKeyHandles, out IntPtr[] mkPtrs, out err))
                {
                    return SynopResult<byte[]>.Err(err);
                }
                if (!IoUtf8PinHelper.TryPinStrings(metaValStrings, "metadata.Value", out metaValHandles, out IntPtr[] mvPtrs, out err))
                {
                    return SynopResult<byte[]>.Err(err);
                }

                Span<IntPtr> tensorPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
                for (int i = 0; i < count; i++)
                {
                    tensorPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
                }

                fixed (IntPtr* pNames = namePtrs)
                fixed (IntPtr* pTensors = tensorPtrs)
                fixed (IntPtr* pMk = mkPtrs)
                fixed (IntPtr* pMv = mvPtrs)
                {
                    nuint needed = 0;
                    uint st = NativeMethodsIo.synop_io_serialize_safetensors(
                        count > 0 ? pNames : null,
                        count > 0 ? pTensors : null,
                        (nuint)count,
                        metaCount > 0 ? pMk : null,
                        metaCount > 0 ? pMv : null,
                        (nuint)metaCount,
                        null,
                        0,
                        &needed
                    );
                    if (st != 0u)
                    {
                        return SynopResult<byte[]>.FromLastError(st);
                    }

                    int n = checked((int)needed);
                    if (n == 0)
                    {
                        return SynopResult<byte[]>.Ok(Array.Empty<byte>());
                    }

                    byte[] bytes = new byte[n];
                    fixed (byte* pOut = bytes)
                    {
                        st = NativeMethodsIo.synop_io_serialize_safetensors(
                            count > 0 ? pNames : null,
                            count > 0 ? pTensors : null,
                            (nuint)count,
                            metaCount > 0 ? pMk : null,
                            metaCount > 0 ? pMv : null,
                            (nuint)metaCount,
                            pOut,
                            (nuint)n,
                            &needed
                        );
                        if (st != 0u)
                        {
                            return SynopResult<byte[]>.FromLastError(st);
                        }
                    }

                    int actual = checked((int)needed);
                    if (actual != bytes.Length)
                    {
                        byte[] resized = new byte[actual];
                        Array.Copy(bytes, resized, actual);
                        bytes = resized;
                    }
                    return SynopResult<byte[]>.Ok(bytes);
                }
            }
            finally
            {
                IoUtf8PinHelper.FreeAll(metaValHandles, metaValHandles.Length);
                IoUtf8PinHelper.FreeAll(metaKeyHandles, metaKeyHandles.Length);
                IoUtf8PinHelper.FreeAll(nameHandles, nameHandles.Length);
            }
        }

        public static unsafe SynopResult<SafetensorsBundle> DeserializeSafetensors(ReadOnlySpan<byte> data)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pData = data)
            {
                uint st = NativeMethodsIo.synop_io_deserialize_safetensors(pData, (nuint)data.Length, &raw);
                return st == 0u
                    ? SynopResult<SafetensorsBundle>.Ok(new SafetensorsBundle(raw))
                    : SynopResult<SafetensorsBundle>.FromLastError(st);
            }
        }

        public static unsafe SynopUnitResult SaveSafetensors(
            string path,
            ReadOnlySpan<string> names,
            ReadOnlySpan<Tensor> tensors,
            ReadOnlySpan<KeyValuePair<string, string>> metadata = default)
        {
            if (path == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "path is null"));
            }
            if (names.Length != tensors.Length)
            {
                return SynopUnitResult.Err(
                    new SynopError(SynopStatus.ErrInvalidArg, "names and tensors must have equal length")
                );
            }

            int pBytes = Encoding.UTF8.GetByteCount(path);
            Span<byte> pathBuf = pBytes < 512 ? stackalloc byte[pBytes + 1] : new byte[pBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pathBuf);

            int count = names.Length;
            int metaCount = metadata.Length;

            string[] metaKeyStrings = metaCount > 0 ? new string[metaCount] : Array.Empty<string>();
            string[] metaValStrings = metaCount > 0 ? new string[metaCount] : Array.Empty<string>();
            for (int i = 0; i < metaCount; i++)
            {
                metaKeyStrings[i] = metadata[i].Key;
                metaValStrings[i] = metadata[i].Value;
            }

            GCHandle[] nameHandles = Array.Empty<GCHandle>();
            GCHandle[] metaKeyHandles = Array.Empty<GCHandle>();
            GCHandle[] metaValHandles = Array.Empty<GCHandle>();
            try
            {
                if (!IoUtf8PinHelper.TryPinStrings(names, "names", out nameHandles, out IntPtr[] namePtrs, out SynopError err))
                {
                    return SynopUnitResult.Err(err);
                }
                if (!IoUtf8PinHelper.TryPinStrings(metaKeyStrings, "metadata.Key", out metaKeyHandles, out IntPtr[] mkPtrs, out err))
                {
                    return SynopUnitResult.Err(err);
                }
                if (!IoUtf8PinHelper.TryPinStrings(metaValStrings, "metadata.Value", out metaValHandles, out IntPtr[] mvPtrs, out err))
                {
                    return SynopUnitResult.Err(err);
                }

                Span<IntPtr> tensorPtrs = count <= 64 ? stackalloc IntPtr[count] : new IntPtr[count];
                for (int i = 0; i < count; i++)
                {
                    tensorPtrs[i] = tensors[i] != null ? tensors[i].RawHandle : IntPtr.Zero;
                }

                fixed (byte* pPath = pathBuf)
                fixed (IntPtr* pNames = namePtrs)
                fixed (IntPtr* pTensors = tensorPtrs)
                fixed (IntPtr* pMk = mkPtrs)
                fixed (IntPtr* pMv = mvPtrs)
                {
                    uint st = NativeMethodsIo.synop_io_save_safetensors(
                        pPath,
                        count > 0 ? pNames : null,
                        count > 0 ? pTensors : null,
                        (nuint)count,
                        metaCount > 0 ? pMk : null,
                        metaCount > 0 ? pMv : null,
                        (nuint)metaCount
                    );
                    return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
                }
            }
            finally
            {
                IoUtf8PinHelper.FreeAll(metaValHandles, metaValHandles.Length);
                IoUtf8PinHelper.FreeAll(metaKeyHandles, metaKeyHandles.Length);
                IoUtf8PinHelper.FreeAll(nameHandles, nameHandles.Length);
            }
        }

        public static unsafe SynopResult<SafetensorsBundle> LoadSafetensors(string path)
        {
            if (path == null)
            {
                return SynopResult<SafetensorsBundle>.Err(SynopStatus.ErrNullPointer, "path is null");
            }
            int pBytes = Encoding.UTF8.GetByteCount(path);
            Span<byte> pathBuf = pBytes < 512 ? stackalloc byte[pBytes + 1] : new byte[pBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pathBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pPath = pathBuf)
            {
                uint st = NativeMethodsIo.synop_io_load_safetensors(pPath, &raw);
                return st == 0u
                    ? SynopResult<SafetensorsBundle>.Ok(new SafetensorsBundle(raw))
                    : SynopResult<SafetensorsBundle>.FromLastError(st);
            }
        }

        // ---- 2. GGML Helpers ----

        public static unsafe SynopResult<GgmlConstants> GetGgmlConstants()
        {
            SynopGgmlConstantsNative raw = default;
            uint st = NativeMethodsIo.synop_io_ggml_constants(&raw);
            return st == 0u
                ? SynopResult<GgmlConstants>.Ok(new GgmlConstants(raw))
                : SynopResult<GgmlConstants>.FromLastError(st);
        }

        public static unsafe SynopResult<string?> GgmlTypeToStorageFormat(uint ggmlType)
        {
            nuint len = 0;
            byte found = 0;
            uint st = NativeMethodsIo.synop_io_ggml_type_to_storage_format(ggmlType, null, 0, &len, &found);
            if (st != 0u)
            {
                return SynopResult<string?>.FromLastError(st);
            }
            if (found == 0)
            {
                return SynopResult<string?>.Ok(null);
            }

            int cap = checked((int)len + 1);
            Span<byte> buf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
            fixed (byte* pBuf = buf)
            {
                st = NativeMethodsIo.synop_io_ggml_type_to_storage_format(ggmlType, pBuf, (nuint)cap, &len, &found);
                if (st != 0u)
                {
                    return SynopResult<string?>.FromLastError(st);
                }
                string result = len > 0
                    ? Encoding.UTF8.GetString(pBuf, checked((int)len))
                    : string.Empty;
                return SynopResult<string?>.Ok(result);
            }
        }

        public static unsafe SynopResult<ulong?> GgmlTensorByteLen(uint ggmlType, ulong numel)
        {
            ulong bytes = 0;
            byte found = 0;
            uint st = NativeMethodsIo.synop_io_ggml_tensor_byte_len(ggmlType, numel, &bytes, &found);
            if (st != 0u)
            {
                return SynopResult<ulong?>.FromLastError(st);
            }
            return found != 0
                ? SynopResult<ulong?>.Ok(bytes)
                : SynopResult<ulong?>.Ok(null);
        }

        // ---- 3. Parallel DataLoader & Samplers ----

        public static unsafe SynopResult<uint[]> BuildSampleIndices(
            nuint datasetLen,
            string? sampler = "sequential",
            ulong seed = 42UL,
            ulong epoch = 0UL,
            nuint worldSize = 1,
            nuint rank = 0,
            bool shuffle = true,
            bool dropLast = false)
        {
            bool hasSampler = !string.IsNullOrEmpty(sampler);
            int sBytes = hasSampler ? Encoding.UTF8.GetByteCount(sampler!) + 1 : 0;
            Span<byte> sBuf = sBytes <= 64 ? stackalloc byte[sBytes] : new byte[sBytes];
            if (hasSampler)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(sampler!, sBuf);
            }

            fixed (byte* pSampler = sBuf)
            {
                byte* samplerPtr = hasSampler ? pSampler : null;
                nuint needed = 0;
                uint st = NativeMethodsIo.synop_io_build_sample_indices(
                    datasetLen,
                    samplerPtr,
                    seed,
                    epoch,
                    worldSize,
                    rank,
                    shuffle,
                    dropLast,
                    null,
                    0,
                    &needed
                );
                if (st != 0u)
                {
                    return SynopResult<uint[]>.FromLastError(st);
                }

                int n = checked((int)needed);
                if (n == 0)
                {
                    return SynopResult<uint[]>.Ok(Array.Empty<uint>());
                }

                uint[] indices = new uint[n];
                fixed (uint* pOut = indices)
                {
                    st = NativeMethodsIo.synop_io_build_sample_indices(
                        datasetLen,
                        samplerPtr,
                        seed,
                        epoch,
                        worldSize,
                        rank,
                        shuffle,
                        dropLast,
                        pOut,
                        (nuint)n,
                        &needed
                    );
                    if (st != 0u)
                    {
                        return SynopResult<uint[]>.FromLastError(st);
                    }
                }

                int actual = checked((int)needed);
                if (actual != indices.Length)
                {
                    uint[] resized = new uint[actual];
                    Array.Copy(indices, resized, actual);
                    indices = resized;
                }
                return SynopResult<uint[]>.Ok(indices);
            }
        }

        public static unsafe SynopResult<uint[][]> ParallelBatchIndices(
            nuint datasetLen,
            nuint batchSize = 32,
            nuint numWorkers = 2,
            bool dropLast = false,
            string? sampler = "sequential",
            ulong seed = 42UL,
            ulong epoch = 0UL)
        {
            bool hasSampler = !string.IsNullOrEmpty(sampler);
            int sBytes = hasSampler ? Encoding.UTF8.GetByteCount(sampler!) + 1 : 0;
            Span<byte> sBuf = sBytes <= 64 ? stackalloc byte[sBytes] : new byte[sBytes];
            if (hasSampler)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(sampler!, sBuf);
            }

            fixed (byte* pSampler = sBuf)
            {
                byte* samplerPtr = hasSampler ? pSampler : null;
                nuint flatLen = 0;
                nuint numBatches = 0;
                uint st = NativeMethodsIo.synop_io_parallel_batch_indices(
                    datasetLen,
                    batchSize,
                    numWorkers,
                    dropLast,
                    samplerPtr,
                    seed,
                    epoch,
                    null,
                    0,
                    &flatLen,
                    null,
                    0,
                    &numBatches
                );
                if (st != 0u)
                {
                    return SynopResult<uint[][]>.FromLastError(st);
                }

                int fLen = checked((int)flatLen);
                int bCount = checked((int)numBatches);
                uint[] flat = fLen > 0 ? new uint[fLen] : Array.Empty<uint>();
                uint[] offsets = new uint[bCount + 1];

                if (bCount > 0 || fLen > 0)
                {
                    fixed (uint* pFlat = flat)
                    fixed (uint* pOffsets = offsets)
                    {
                        st = NativeMethodsIo.synop_io_parallel_batch_indices(
                            datasetLen,
                            batchSize,
                            numWorkers,
                            dropLast,
                            samplerPtr,
                            seed,
                            epoch,
                            fLen > 0 ? pFlat : null,
                            (nuint)fLen,
                            &flatLen,
                            pOffsets,
                            (nuint)offsets.Length,
                            &numBatches
                        );
                        if (st != 0u)
                        {
                            return SynopResult<uint[][]>.FromLastError(st);
                        }
                    }
                }

                int actualBatches = checked((int)numBatches);
                uint[][] batches = new uint[actualBatches][];
                for (int b = 0; b < actualBatches; b++)
                {
                    int start = checked((int)offsets[b]);
                    int end = checked((int)offsets[b + 1]);
                    int len = end - start;
                    uint[] batch = len > 0 ? new uint[len] : Array.Empty<uint>();
                    if (len > 0)
                    {
                        Array.Copy(flat, start, batch, 0, len);
                    }
                    batches[b] = batch;
                }
                return SynopResult<uint[][]>.Ok(batches);
            }
        }

        // ---- 4. Full 29-Symbol Format Catalog ----

        public static unsafe SynopResult<IoFormatCatalog> FormatCatalog()
        {
            SynopIoFormatCatalogNative raw = default;
            uint st = NativeMethodsIo.synop_io_format_catalog(&raw);
            return st == 0u
                ? SynopResult<IoFormatCatalog>.Ok(new IoFormatCatalog(raw))
                : SynopResult<IoFormatCatalog>.FromLastError(st);
        }
    }
}
