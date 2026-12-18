package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.VarHandle;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_io.h} (3 C99 POD structs, 36 functions).
 */
public final class NativeIo {
    private NativeIo() {}

    // =========================================================================
    // C99 POD Struct Layouts (3/3 verified against SYNOP_STATIC_ASSERT in synop_c_io.h)
    // =========================================================================

    /** {@code SynopGgmlConstants}: 36 bytes, align 4. */
    public static final StructLayout GGML_CONSTANTS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("f32"),
            ValueLayout.JAVA_INT.withName("f16"),
            ValueLayout.JAVA_INT.withName("bf16"),
            ValueLayout.JAVA_INT.withName("q4_0"),
            ValueLayout.JAVA_INT.withName("q8_0"),
            ValueLayout.JAVA_INT.withName("q4_k"),
            ValueLayout.JAVA_INT.withName("q5_k"),
            ValueLayout.JAVA_INT.withName("q6_k"),
            ValueLayout.JAVA_INT.withName("iq2_xxs")
    );

    public static final VarHandle VH_GGML_F32 =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("f32"));
    public static final VarHandle VH_GGML_F16 =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("f16"));
    public static final VarHandle VH_GGML_BF16 =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("bf16"));
    public static final VarHandle VH_GGML_Q4_0 =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("q4_0"));
    public static final VarHandle VH_GGML_Q8_0 =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("q8_0"));
    public static final VarHandle VH_GGML_Q4_K =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("q4_k"));
    public static final VarHandle VH_GGML_Q5_K =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("q5_k"));
    public static final VarHandle VH_GGML_Q6_K =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("q6_k"));
    public static final VarHandle VH_GGML_IQ2_XXS =
            GGML_CONSTANTS_LAYOUT.varHandle(PathElement.groupElement("iq2_xxs"));

    /** {@code SynopGgufTensorInfo}: 288 bytes, align 8. */
    public static final StructLayout GGUF_TENSOR_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(8, ValueLayout.JAVA_LONG).withName("dims"),
            ValueLayout.JAVA_LONG.withName("offset"),
            ValueLayout.JAVA_LONG.withName("byte_len"),
            ValueLayout.JAVA_INT.withName("rank"),
            ValueLayout.JAVA_INT.withName("ggml_type"),
            ValueLayout.JAVA_BYTE.withName("has_storage_format"),
            MemoryLayout.paddingLayout(7),
            MemoryLayout.sequenceLayout(128, ValueLayout.JAVA_BYTE).withName("name"),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("storage_format")
    );

    public static final VarHandle VH_GGUF_DIMS_ELEM = GGUF_TENSOR_INFO_LAYOUT.varHandle(
            PathElement.groupElement("dims"), PathElement.sequenceElement());
    public static final VarHandle VH_GGUF_OFFSET =
            GGUF_TENSOR_INFO_LAYOUT.varHandle(PathElement.groupElement("offset"));
    public static final VarHandle VH_GGUF_BYTE_LEN =
            GGUF_TENSOR_INFO_LAYOUT.varHandle(PathElement.groupElement("byte_len"));
    public static final VarHandle VH_GGUF_RANK =
            GGUF_TENSOR_INFO_LAYOUT.varHandle(PathElement.groupElement("rank"));
    public static final VarHandle VH_GGUF_GGML_TYPE =
            GGUF_TENSOR_INFO_LAYOUT.varHandle(PathElement.groupElement("ggml_type"));
    public static final VarHandle VH_GGUF_HAS_STORAGE_FORMAT =
            GGUF_TENSOR_INFO_LAYOUT.varHandle(PathElement.groupElement("has_storage_format"));
    public static final long OFF_GGUF_NAME =
            GGUF_TENSOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("name"));
    public static final long OFF_GGUF_STORAGE_FORMAT =
            GGUF_TENSOR_INFO_LAYOUT.byteOffset(PathElement.groupElement("storage_format"));

    /** {@code SynopIoFormatCatalog}: 60 bytes, align 4. */
    public static final StructLayout IO_FORMAT_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("ggml_type_f32"),
            ValueLayout.JAVA_INT.withName("ggml_type_f16"),
            ValueLayout.JAVA_INT.withName("ggml_type_bf16"),
            ValueLayout.JAVA_INT.withName("ggml_type_q4_0"),
            ValueLayout.JAVA_INT.withName("ggml_type_q8_0"),
            ValueLayout.JAVA_INT.withName("ggml_type_q4_k"),
            ValueLayout.JAVA_INT.withName("ggml_type_q5_k"),
            ValueLayout.JAVA_INT.withName("ggml_type_q6_k"),
            ValueLayout.JAVA_INT.withName("ggml_type_iq2_xxs"),
            ValueLayout.JAVA_INT.withName("gguf_tensor_info_bytes"),
            ValueLayout.JAVA_INT.withName("gguf_meta_value_bytes"),
            ValueLayout.JAVA_INT.withName("dataloader_config_bytes"),
            ValueLayout.JAVA_INT.withName("sampler_kind_bytes"),
            ValueLayout.JAVA_INT.withName("mmap_file_bytes"),
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count")
    );

    public static final VarHandle VH_CAT_GGML_F32 =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_f32"));
    public static final VarHandle VH_CAT_GGML_F16 =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_f16"));
    public static final VarHandle VH_CAT_GGML_BF16 =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_bf16"));
    public static final VarHandle VH_CAT_GGML_Q4_0 =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_q4_0"));
    public static final VarHandle VH_CAT_GGML_Q8_0 =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_q8_0"));
    public static final VarHandle VH_CAT_GGML_Q4_K =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_q4_k"));
    public static final VarHandle VH_CAT_GGML_Q5_K =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_q5_k"));
    public static final VarHandle VH_CAT_GGML_Q6_K =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_q6_k"));
    public static final VarHandle VH_CAT_GGML_IQ2_XXS =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("ggml_type_iq2_xxs"));
    public static final VarHandle VH_CAT_GGUF_TENSOR_INFO_BYTES =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_tensor_info_bytes"));
    public static final VarHandle VH_CAT_GGUF_META_VALUE_BYTES =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gguf_meta_value_bytes"));
    public static final VarHandle VH_CAT_DATALOADER_CONFIG_BYTES =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("dataloader_config_bytes"));
    public static final VarHandle VH_CAT_SAMPLER_KIND_BYTES =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sampler_kind_bytes"));
    public static final VarHandle VH_CAT_MMAP_FILE_BYTES =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("mmap_file_bytes"));
    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            IO_FORMAT_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));

    // =========================================================================
    // 1. Safetensors v1 (8 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_IO_SERIALIZE_SAFETENSORS = SynopNativeLib.downcall(
            "synop_io_serialize_safetensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_DESERIALIZE_SAFETENSORS = SynopNativeLib.downcall(
            "synop_io_deserialize_safetensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_SAVE_SAFETENSORS = SynopNativeLib.downcall(
            "synop_io_save_safetensors",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG));

    public static final MethodHandle SYNOP_IO_LOAD_SAFETENSORS = SynopNativeLib.downcall(
            "synop_io_load_safetensors",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_BUNDLE_FREE = SynopNativeLib.downcall(
            "synop_io_bundle_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_BUNDLE_LEN = SynopNativeLib.downcall(
            "synop_io_bundle_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_BUNDLE_KEY_AT = SynopNativeLib.downcall(
            "synop_io_bundle_key_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_BUNDLE_GET_TENSOR = SynopNativeLib.downcall(
            "synop_io_bundle_get_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 2. GGUF v3 (20 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_IO_GGML_CONSTANTS = SynopNativeLib.downcall(
            "synop_io_ggml_constants",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGML_TYPE_TO_STORAGE_FORMAT = SynopNativeLib.downcall(
            "synop_io_ggml_type_to_storage_format",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGML_TENSOR_BYTE_LEN = SynopNativeLib.downcall(
            "synop_io_ggml_tensor_byte_len",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_NEW = SynopNativeLib.downcall(
            "synop_io_gguf_writer_new",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_FREE = SynopNativeLib.downcall(
            "synop_io_gguf_writer_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_ADD_META_STR = SynopNativeLib.downcall(
            "synop_io_gguf_writer_add_meta_str",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_ADD_META_U32 = SynopNativeLib.downcall(
            "synop_io_gguf_writer_add_meta_u32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_ADD_META_F32 = SynopNativeLib.downcall(
            "synop_io_gguf_writer_add_meta_f32",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_ADD_META_BOOL = SynopNativeLib.downcall(
            "synop_io_gguf_writer_add_meta_bool",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_ADD_DENSE_TENSOR = SynopNativeLib.downcall(
            "synop_io_gguf_writer_add_dense_tensor",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_FINISH_BYTES = SynopNativeLib.downcall(
            "synop_io_gguf_writer_finish_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_WRITER_SAVE = SynopNativeLib.downcall(
            "synop_io_gguf_writer_save",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_PARSE = SynopNativeLib.downcall(
            "synop_io_gguf_file_parse",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_LOAD = SynopNativeLib.downcall(
            "synop_io_gguf_file_load",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_FREE = SynopNativeLib.downcall(
            "synop_io_gguf_file_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_VERSION = SynopNativeLib.downcall(
            "synop_io_gguf_file_version",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_DATA_SECTION_OFFSET = SynopNativeLib.downcall(
            "synop_io_gguf_file_data_section_offset",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_TENSOR_COUNT = SynopNativeLib.downcall(
            "synop_io_gguf_file_tensor_count",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_TENSOR_INFO_AT = SynopNativeLib.downcall(
            "synop_io_gguf_file_tensor_info_at",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_GGUF_FILE_TENSOR_BYTES = SynopNativeLib.downcall(
            "synop_io_gguf_file_tensor_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Zero-Copy OS MmapFile (5 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_IO_MMAP_OPEN = SynopNativeLib.downcall(
            "synop_io_mmap_open",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_MMAP_FREE = SynopNativeLib.downcall(
            "synop_io_mmap_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_MMAP_LEN = SynopNativeLib.downcall(
            "synop_io_mmap_len",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_MMAP_IS_EMPTY = SynopNativeLib.downcall(
            "synop_io_mmap_is_empty",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_MMAP_READ_BYTES = SynopNativeLib.downcall(
            "synop_io_mmap_read_bytes",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Parallel DataLoader & Samplers (2 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_IO_BUILD_SAMPLE_INDICES = SynopNativeLib.downcall(
            "synop_io_build_sample_indices",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_IO_PARALLEL_BATCH_INDICES = SynopNativeLib.downcall(
            "synop_io_parallel_batch_indices",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Full 29-Symbol Format Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_IO_FORMAT_CATALOG = SynopNativeLib.downcall(
            "synop_io_format_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
