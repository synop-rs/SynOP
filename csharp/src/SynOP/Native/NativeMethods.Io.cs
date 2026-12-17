using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 2 `synop-io` POD Structs (exact C99 ABI parity with synop_c_io.h)
    // ============================================================================

    /// <summary>Exact 36-byte C99 POD matching SynopGgmlConstants (SYNOP_STATIC_ASSERT == 36).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopGgmlConstantsNative
    {
        public uint F32;
        public uint F16;
        public uint Bf16;
        public uint Q4_0;
        public uint Q8_0;
        public uint Q4K;
        public uint Q5K;
        public uint Q6K;
        public uint Iq2Xxs;
    }

    /// <summary>Exact 288-byte C99 POD matching SynopGgufTensorInfo (SYNOP_STATIC_ASSERT == 288).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopGgufTensorInfoNative
    {
        public fixed ulong Dims[8];
        public ulong Offset;
        public ulong ByteLen;
        public uint Rank;
        public uint GgmlType;
        public byte HasStorageFormat;
        public fixed byte Pad0[7];
        public fixed byte Name[128];
        public fixed byte StorageFormat[64];
    }

    /// <summary>Exact 60-byte C99 POD matching SynopIoFormatCatalog (SYNOP_STATIC_ASSERT == 60).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopIoFormatCatalogNative
    {
        public uint GgmlTypeF32;
        public uint GgmlTypeF16;
        public uint GgmlTypeBf16;
        public uint GgmlTypeQ4_0;
        public uint GgmlTypeQ8_0;
        public uint GgmlTypeQ4K;
        public uint GgmlTypeQ5K;
        public uint GgmlTypeQ6K;
        public uint GgmlTypeIq2Xxs;
        public uint GgufTensorInfoBytes;
        public uint GgufMetaValueBytes;
        public uint DataloaderConfigBytes;
        public uint SamplerKindBytes;
        public uint MmapFileBytes;
        public uint PubUseSymbolCount;
    }

    /// <summary>
    /// Layer 2 `synop-io` P/Invoke declarations over Pure C99 `synop_c_io.h` (`libsynop_ffi`).
    /// Covers 100.0% of all 36 symbols (Safetensors v1, GGUF v3, OS MmapFile, Parallel DataLoader
    /// &amp; Samplers, and Format Catalog) with strictly blittable signatures for Unity Mono,
    /// Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsIo
    {
        static NativeMethodsIo()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Safetensors v1 (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_serialize_safetensors(
            IntPtr* names,
            IntPtr* tensors,
            nuint count,
            IntPtr* metaKeys,
            IntPtr* metaVals,
            nuint metaCount,
            byte* outBytes,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_deserialize_safetensors(
            byte* data,
            nuint len,
            IntPtr* outBundle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_save_safetensors(
            byte* pathCstr,
            IntPtr* names,
            IntPtr* tensors,
            nuint count,
            IntPtr* metaKeys,
            IntPtr* metaVals,
            nuint metaCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_load_safetensors(
            byte* pathCstr,
            IntPtr* outBundle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_io_bundle_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_bundle_len(
            IntPtr handle,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_bundle_key_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_bundle_get_tensor(
            IntPtr handle,
            byte* nameCstr,
            IntPtr* outHandle
        );

        // ============================================================================
        // 2. GGUF v3 (20 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_ggml_constants(
            SynopGgmlConstantsNative* outConstants
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_ggml_type_to_storage_format(
            uint ggmlType,
            byte* outBuf,
            nuint cap,
            nuint* outLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_ggml_tensor_byte_len(
            uint ggmlType,
            ulong numel,
            ulong* outByteLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_new(
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_io_gguf_writer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_add_meta_str(
            IntPtr handle,
            byte* keyCstr,
            byte* valCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_add_meta_u32(
            IntPtr handle,
            byte* keyCstr,
            uint val
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_add_meta_f32(
            IntPtr handle,
            byte* keyCstr,
            float val
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_add_meta_bool(
            IntPtr handle,
            byte* keyCstr,
            [MarshalAs(UnmanagedType.I1)] bool val
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_add_dense_tensor(
            IntPtr handle,
            byte* nameCstr,
            IntPtr tensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_finish_bytes(
            IntPtr handle,
            byte* outBytes,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_writer_save(
            IntPtr handle,
            byte* pathCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_parse(
            byte* data,
            nuint len,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_load(
            byte* pathCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_io_gguf_file_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_version(
            IntPtr handle,
            uint* outVersion
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_data_section_offset(
            IntPtr handle,
            nuint* outOffset
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_tensor_count(
            IntPtr handle,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_tensor_info_at(
            IntPtr handle,
            nuint index,
            SynopGgufTensorInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_gguf_file_tensor_bytes(
            IntPtr handle,
            byte* nameCstr,
            byte* outBytes,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 3. Zero-Copy OS MmapFile (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_mmap_open(
            byte* pathCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_io_mmap_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_mmap_len(
            IntPtr handle,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_mmap_is_empty(
            IntPtr handle,
            byte* outEmpty
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_mmap_read_bytes(
            IntPtr handle,
            nuint offset,
            nuint length,
            byte* outBytes,
            nuint cap,
            nuint* outReadLen
        );

        // ============================================================================
        // 4. Parallel DataLoader & Samplers (2 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_build_sample_indices(
            nuint datasetLen,
            byte* samplerCstr,
            ulong seed,
            ulong epoch,
            nuint worldSize,
            nuint rank,
            [MarshalAs(UnmanagedType.I1)] bool shuffle,
            [MarshalAs(UnmanagedType.I1)] bool dropLast,
            uint* outIndices,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_parallel_batch_indices(
            nuint datasetLen,
            nuint batchSize,
            nuint numWorkers,
            [MarshalAs(UnmanagedType.I1)] bool dropLast,
            byte* samplerCstr,
            ulong seed,
            ulong epoch,
            uint* outFlatIndices,
            nuint flatCap,
            nuint* outFlatLen,
            uint* outBatchOffsets,
            nuint offsetsCap,
            nuint* outNumBatches
        );

        // ============================================================================
        // 5. Full 29-Symbol Format Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_io_format_catalog(
            SynopIoFormatCatalogNative* outCatalog
        );
    }
}
