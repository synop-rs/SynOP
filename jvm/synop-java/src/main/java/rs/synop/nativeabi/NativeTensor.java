package rs.synop.nativeabi;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.invoke.VarHandle;
import java.nio.charset.StandardCharsets;
import rs.synop.core.Tensor;

/**
 * Exact Panama FFM struct layouts and downcall {@link MethodHandle} bindings for
 * {@code cpp/include/synop/synop_c_tensor.h} (6 C99 POD structs, 58 functions).
 */
public final class NativeTensor {
    private NativeTensor() {}

    private static final MethodHandle TENSOR_FROM_RAW_HANDLE;

    static {
        try {
            TENSOR_FROM_RAW_HANDLE = MethodHandles.privateLookupIn(Tensor.class, MethodHandles.lookup())
                    .findStatic(
                            Tensor.class,
                            "fromRawHandle",
                            MethodType.methodType(Tensor.class, MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    /**
     * Adopts a newly-allocated Rust {@code SynopTensorHandle*} into an RAII {@link Tensor}.
     */
    public static Tensor adoptTensorHandle(MemorySegment rawHandle) {
        try {
            return (Tensor) TENSOR_FROM_RAW_HANDLE.invokeExact(rawHandle);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Reads a NUL-terminated UTF-8 string from a fixed-capacity byte array inside a POD struct.
     */
    public static String readFixedCString(MemorySegment segment, long offset, long maxBytes) {
        long len = 0L;
        while (len < maxBytes && segment.get(ValueLayout.JAVA_BYTE, offset + len) != 0) {
            len++;
        }
        if (len == 0L) {
            return "";
        }
        byte[] bytes = segment.asSlice(offset, len).toArray(ValueLayout.JAVA_BYTE);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    // =========================================================================
    // C99 POD Struct Layouts (6/6 verified against SYNOP_STATIC_ASSERT in synop_c_tensor.h)
    // =========================================================================

    /** {@code SynopTensorMetaInfo}: 184 bytes, align 8. */
    public static final StructLayout TENSOR_META_INFO_LAYOUT = MemoryLayout.structLayout(
            MemoryLayout.sequenceLayout(5, ValueLayout.JAVA_LONG).withName("dims"),
            MemoryLayout.sequenceLayout(5, ValueLayout.JAVA_LONG).withName("strides"),
            ValueLayout.JAVA_LONG.withName("numel"),
            ValueLayout.JAVA_LONG.withName("byte_offset"),
            ValueLayout.JAVA_LONG.withName("byte_len"),
            ValueLayout.JAVA_INT.withName("rank"),
            ValueLayout.JAVA_INT.withName("flags"),
            ValueLayout.JAVA_BYTE.withName("is_contiguous"),
            ValueLayout.JAVA_BYTE.withName("is_conjugated"),
            ValueLayout.JAVA_BYTE.withName("is_negated"),
            MemoryLayout.paddingLayout(5),
            MemoryLayout.sequenceLayout(64, ValueLayout.JAVA_BYTE).withName("storage_format")
    );

    public static final VarHandle VH_META_DIMS_ELEM = TENSOR_META_INFO_LAYOUT.varHandle(
            PathElement.groupElement("dims"), PathElement.sequenceElement());
    public static final VarHandle VH_META_STRIDES_ELEM = TENSOR_META_INFO_LAYOUT.varHandle(
            PathElement.groupElement("strides"), PathElement.sequenceElement());
    public static final VarHandle VH_META_NUMEL =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("numel"));
    public static final VarHandle VH_META_BYTE_OFFSET =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("byte_offset"));
    public static final VarHandle VH_META_BYTE_LEN =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("byte_len"));
    public static final VarHandle VH_META_RANK =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("rank"));
    public static final VarHandle VH_META_FLAGS =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("flags"));
    public static final VarHandle VH_META_IS_CONTIGUOUS =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("is_contiguous"));
    public static final VarHandle VH_META_IS_CONJUGATED =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("is_conjugated"));
    public static final VarHandle VH_META_IS_NEGATED =
            TENSOR_META_INFO_LAYOUT.varHandle(PathElement.groupElement("is_negated"));
    public static final long OFF_META_STORAGE_FORMAT =
            TENSOR_META_INFO_LAYOUT.byteOffset(PathElement.groupElement("storage_format"));

    /** {@code SynopLinalgTelemetryInfo}: 24 bytes, align 8. */
    public static final StructLayout LINALG_TELEMETRY_INFO_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("cusolver_handle_creates"),
            ValueLayout.JAVA_LONG.withName("cusolver_svd_calls"),
            ValueLayout.JAVA_LONG.withName("gpu_krylov_kernel_launches")
    );

    public static final VarHandle VH_TELEM_CUSOLVER_HANDLE_CREATES =
            LINALG_TELEMETRY_INFO_LAYOUT.varHandle(PathElement.groupElement("cusolver_handle_creates"));
    public static final VarHandle VH_TELEM_CUSOLVER_SVD_CALLS =
            LINALG_TELEMETRY_INFO_LAYOUT.varHandle(PathElement.groupElement("cusolver_svd_calls"));
    public static final VarHandle VH_TELEM_GPU_KRYLOV_KERNEL_LAUNCHES =
            LINALG_TELEMETRY_INFO_LAYOUT.varHandle(PathElement.groupElement("gpu_krylov_kernel_launches"));

    /** {@code SynopSlogdetResult}: 16 bytes, align 8. */
    public static final StructLayout SLOGDET_RESULT_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("sign"),
            ValueLayout.JAVA_DOUBLE.withName("logabsdet")
    );

    public static final VarHandle VH_SLOGDET_SIGN =
            SLOGDET_RESULT_LAYOUT.varHandle(PathElement.groupElement("sign"));
    public static final VarHandle VH_SLOGDET_LOGABSDET =
            SLOGDET_RESULT_LAYOUT.varHandle(PathElement.groupElement("logabsdet"));

    /** {@code SynopKrylovStats}: 16 bytes, align 8. */
    public static final StructLayout KRYLOV_STATS_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_DOUBLE.withName("rel_residual"),
            ValueLayout.JAVA_INT.withName("iterations"),
            MemoryLayout.paddingLayout(4)
    );

    public static final VarHandle VH_KRYLOV_REL_RESIDUAL =
            KRYLOV_STATS_LAYOUT.varHandle(PathElement.groupElement("rel_residual"));
    public static final VarHandle VH_KRYLOV_ITERATIONS =
            KRYLOV_STATS_LAYOUT.varHandle(PathElement.groupElement("iterations"));

    /** {@code SynopRadiusNeighbor}: 16 bytes, align 8. */
    public static final StructLayout RADIUS_NEIGHBOR_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("query_idx"),
            ValueLayout.JAVA_INT.withName("point_idx"),
            ValueLayout.JAVA_DOUBLE.withName("dist")
    );

    public static final VarHandle VH_RADIUS_QUERY_IDX =
            RADIUS_NEIGHBOR_LAYOUT.varHandle(PathElement.groupElement("query_idx"));
    public static final VarHandle VH_RADIUS_POINT_IDX =
            RADIUS_NEIGHBOR_LAYOUT.varHandle(PathElement.groupElement("point_idx"));
    public static final VarHandle VH_RADIUS_DIST =
            RADIUS_NEIGHBOR_LAYOUT.varHandle(PathElement.groupElement("dist"));

    /** {@code SynopTensorBackendCatalog}: 48 bytes, align 8. */
    public static final StructLayout TENSOR_BACKEND_CATALOG_LAYOUT = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("cusolver_handle_creates"),
            ValueLayout.JAVA_LONG.withName("cusolver_svd_calls"),
            ValueLayout.JAVA_LONG.withName("gpu_krylov_kernel_launches"),
            ValueLayout.JAVA_INT.withName("cusolver_vtable_bytes"),
            ValueLayout.JAVA_INT.withName("csr_device_buffers_bytes"),
            ValueLayout.JAVA_INT.withName("inline_shape_strides_bytes"),
            ValueLayout.JAVA_INT.withName("tensor_meta_bytes"),
            ValueLayout.JAVA_INT.withName("pub_use_symbol_count"),
            ValueLayout.JAVA_BYTE.withName("linalg_backends_registered"),
            ValueLayout.JAVA_BYTE.withName("sparse_spatial_backends_registered"),
            MemoryLayout.paddingLayout(2)
    );

    public static final VarHandle VH_CAT_CUSOLVER_HANDLE_CREATES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cusolver_handle_creates"));
    public static final VarHandle VH_CAT_CUSOLVER_SVD_CALLS =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cusolver_svd_calls"));
    public static final VarHandle VH_CAT_GPU_KRYLOV_KERNEL_LAUNCHES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("gpu_krylov_kernel_launches"));
    public static final VarHandle VH_CAT_CUSOLVER_VTABLE_BYTES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("cusolver_vtable_bytes"));
    public static final VarHandle VH_CAT_CSR_DEVICE_BUFFERS_BYTES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("csr_device_buffers_bytes"));
    public static final VarHandle VH_CAT_INLINE_SHAPE_STRIDES_BYTES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("inline_shape_strides_bytes"));
    public static final VarHandle VH_CAT_TENSOR_META_BYTES =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("tensor_meta_bytes"));
    public static final VarHandle VH_CAT_PUB_USE_SYMBOL_COUNT =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("pub_use_symbol_count"));
    public static final VarHandle VH_CAT_LINALG_BACKENDS_REGISTERED =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("linalg_backends_registered"));
    public static final VarHandle VH_CAT_SPARSE_SPATIAL_BACKENDS_REGISTERED =
            TENSOR_BACKEND_CATALOG_LAYOUT.varHandle(PathElement.groupElement("sparse_spatial_backends_registered"));

    // =========================================================================
    // 1. Einsum & Meta (4 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_TENSOR_EINSUM = SynopNativeLib.downcall(
            "synop_tensor_einsum",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_PARSE_EINSUM_SPEC = SynopNativeLib.downcall(
            "synop_tensor_parse_einsum_spec",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_TENSOR_META_INFO = SynopNativeLib.downcall(
            "synop_tensor_meta_info",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_TELEMETRY_COUNTERS = SynopNativeLib.downcall(
            "synop_linalg_telemetry_counters",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    // =========================================================================
    // 2. Exact Linear Algebra (17 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_LINALG_CHOLESKY = SynopNativeLib.downcall(
            "synop_linalg_cholesky",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_LU = SynopNativeLib.downcall(
            "synop_linalg_lu",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_QR = SynopNativeLib.downcall(
            "synop_linalg_qr",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_EIGH = SynopNativeLib.downcall(
            "synop_linalg_eigh",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_SVD = SynopNativeLib.downcall(
            "synop_linalg_svd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_SOLVE = SynopNativeLib.downcall(
            "synop_linalg_solve",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_TRIANGULAR_SOLVE = SynopNativeLib.downcall(
            "synop_linalg_triangular_solve",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_INV = SynopNativeLib.downcall(
            "synop_linalg_inv",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_PINV = SynopNativeLib.downcall(
            "synop_linalg_pinv",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_DET = SynopNativeLib.downcall(
            "synop_linalg_det",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_SLOGDET = SynopNativeLib.downcall(
            "synop_linalg_slogdet",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_MATRIX_NORM = SynopNativeLib.downcall(
            "synop_linalg_matrix_norm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_NUCLEAR_NORM = SynopNativeLib.downcall(
            "synop_linalg_nuclear_norm",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_COND = SynopNativeLib.downcall(
            "synop_linalg_cond",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_MATRIX_EXP = SynopNativeLib.downcall(
            "synop_linalg_matrix_exp",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_MATRIX_SQRT_SPD = SynopNativeLib.downcall(
            "synop_linalg_matrix_sqrt_spd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_NEWTON_SCHULZ_ORTHOGONALIZE = SynopNativeLib.downcall(
            "synop_linalg_newton_schulz_orthogonalize",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 3. Krylov Iterative Solvers, Randomized Spectral Ops & Scaled/Grouped GEMM (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_LINALG_SOLVE_CG = SynopNativeLib.downcall(
            "synop_linalg_solve_cg",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_SOLVE_GMRES = SynopNativeLib.downcall(
            "synop_linalg_solve_gmres",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_SHORT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_DOUBLE,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_RANDOMIZED_SVD = SynopNativeLib.downcall(
            "synop_linalg_randomized_svd",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_HUTCHINSON_TRACE = SynopNativeLib.downcall(
            "synop_linalg_hutchinson_trace",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_SCALED_MM = SynopNativeLib.downcall(
            "synop_linalg_scaled_mm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_LINALG_GROUPED_MM = SynopNativeLib.downcall(
            "synop_linalg_grouped_mm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_BOOLEAN,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 4. Sparse Matrices: CSR (9), COO (5), CSC (5), BSR (5) = 24 functions
    // =========================================================================

    public static final MethodHandle SYNOP_SPARSE_CSR_FROM_DENSE = SynopNativeLib.downcall(
            "synop_sparse_csr_from_dense",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_FREE = SynopNativeLib.downcall(
            "synop_sparse_csr_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_SHAPE = SynopNativeLib.downcall(
            "synop_sparse_csr_shape",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_NNZ = SynopNativeLib.downcall(
            "synop_sparse_csr_nnz",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_TRANSPOSE = SynopNativeLib.downcall(
            "synop_sparse_csr_transpose",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_TO_CSC = SynopNativeLib.downcall(
            "synop_sparse_csr_to_csc",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_SPMM = SynopNativeLib.downcall(
            "synop_sparse_csr_spmm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_SPMV = SynopNativeLib.downcall(
            "synop_sparse_csr_spmv",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSR_SDDMM = SynopNativeLib.downcall(
            "synop_sparse_csr_sddmm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_COO_NEW = SynopNativeLib.downcall(
            "synop_sparse_coo_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_COO_FREE = SynopNativeLib.downcall(
            "synop_sparse_coo_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_COO_SHAPE = SynopNativeLib.downcall(
            "synop_sparse_coo_shape",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_COO_NNZ = SynopNativeLib.downcall(
            "synop_sparse_coo_nnz",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_COO_TO_CSR = SynopNativeLib.downcall(
            "synop_sparse_coo_to_csr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSC_FROM_CSR = SynopNativeLib.downcall(
            "synop_sparse_csc_from_csr",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSC_FREE = SynopNativeLib.downcall(
            "synop_sparse_csc_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSC_SHAPE = SynopNativeLib.downcall(
            "synop_sparse_csc_shape",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSC_NNZ = SynopNativeLib.downcall(
            "synop_sparse_csc_nnz",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_CSC_SPMM = SynopNativeLib.downcall(
            "synop_sparse_csc_spmm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_BSR_NEW = SynopNativeLib.downcall(
            "synop_sparse_bsr_new",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_BSR_FREE = SynopNativeLib.downcall(
            "synop_sparse_bsr_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_BSR_SHAPE = SynopNativeLib.downcall(
            "synop_sparse_bsr_shape",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_BSR_NNZ = SynopNativeLib.downcall(
            "synop_sparse_bsr_nnz",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPARSE_BSR_SPMM = SynopNativeLib.downcall(
            "synop_sparse_bsr_spmm",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 5. Spatial & Graph Primitives (6 functions)
    // =========================================================================

    public static final MethodHandle SYNOP_SPATIAL_KNN_SEARCH = SynopNativeLib.downcall(
            "synop_spatial_knn_search",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPATIAL_RADIUS_SEARCH = SynopNativeLib.downcall(
            "synop_spatial_radius_search",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPATIAL_BALL_QUERY = SynopNativeLib.downcall(
            "synop_spatial_ball_query",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPATIAL_FARTHEST_POINT_SAMPLING = SynopNativeLib.downcall(
            "synop_spatial_farthest_point_sampling",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPATIAL_SCATTER_REDUCE = SynopNativeLib.downcall(
            "synop_spatial_scatter_reduce",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS));

    public static final MethodHandle SYNOP_SPATIAL_SCATTER_SOFTMAX = SynopNativeLib.downcall(
            "synop_spatial_scatter_softmax",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS));

    // =========================================================================
    // 6. Full 45-Symbol Backend Catalog (1 function)
    // =========================================================================

    public static final MethodHandle SYNOP_TENSOR_BACKEND_CATALOG = SynopNativeLib.downcall(
            "synop_tensor_backend_catalog",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
}
