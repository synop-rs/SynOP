using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 2 `synop-tensor` POD Structs (exact C99 ABI parity with synop_c_tensor.h)
    // ============================================================================

    /// <summary>Exact 184-byte C99 POD matching SynopTensorMetaInfo (SYNOP_STATIC_ASSERT == 184).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopTensorMetaInfoNative
    {
        public fixed long Dims[5];
        public fixed long Strides[5];
        public ulong Numel;
        public ulong ByteOffset;
        public ulong ByteLen;
        public uint Rank;
        public uint Flags;
        public byte IsContiguous;
        public byte IsConjugated;
        public byte IsNegated;
        public fixed byte Pad0[5];
        public fixed byte StorageFormat[64];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopLinalgTelemetryInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopLinalgTelemetryInfoNative
    {
        public ulong CusolverHandleCreates;
        public ulong CusolverSvdCalls;
        public ulong GpuKrylovKernelLaunches;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopSlogdetResult (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopSlogdetResultNative
    {
        public double Sign;
        public double Logabsdet;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopKrylovStats (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopKrylovStatsNative
    {
        public double RelResidual;
        public uint Iterations;
        public uint Pad0;
    }

    /// <summary>Exact 16-byte C99 POD matching SynopRadiusNeighbor (SYNOP_STATIC_ASSERT == 16).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopRadiusNeighborNative
    {
        public uint QueryIdx;
        public uint PointIdx;
        public double Dist;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopTensorBackendCatalog (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopTensorBackendCatalogNative
    {
        public ulong CusolverHandleCreates;
        public ulong CusolverSvdCalls;
        public ulong GpuKrylovKernelLaunches;
        public uint CusolverVtableBytes;
        public uint CsrDeviceBuffersBytes;
        public uint InlineShapeStridesBytes;
        public uint TensorMetaBytes;
        public uint PubUseSymbolCount;
        public byte LinalgBackendsRegistered;
        public byte SparseSpatialBackendsRegistered;
        public fixed byte Pad0[2];
    }

    /// <summary>
    /// Layer 2 `synop-tensor` P/Invoke declarations over Pure C99 `synop_c_tensor.h` (`libsynop_ffi`).
    /// Covers 100.0% of all 58 symbols (Einsum/Meta, Exact Linalg, Krylov/Spectral/GEMM,
    /// Sparse CSR/COO/CSC/BSR, Spatial/Graph, and Backend Catalog) with strictly blittable
    /// signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsTensor
    {
        static NativeMethodsTensor()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. Einsum & Meta (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_einsum(
            byte* equationCstr,
            IntPtr* operands,
            nuint numOperands,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_parse_einsum_spec(
            byte* equationCstr,
            uint* operandRanks,
            nuint numOperands,
            byte* outOutputSubscripts,
            nuint outCap,
            nuint* outLen,
            nuint* outInputCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_meta_info(
            IntPtr handle,
            SynopTensorMetaInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_telemetry_counters(
            SynopLinalgTelemetryInfoNative* outInfo
        );

        // ============================================================================
        // 2. Exact Linear Algebra (17 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_cholesky(
            IntPtr a,
            [MarshalAs(UnmanagedType.I1)] bool upper,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_lu(
            IntPtr a,
            IntPtr* outL,
            IntPtr* outU,
            uint* outP,
            nuint pCap,
            nuint* outPLen,
            double* outSign
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_qr(
            IntPtr a,
            [MarshalAs(UnmanagedType.I1)] bool fullMatrices,
            IntPtr* outQ,
            IntPtr* outR
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_eigh(
            IntPtr a,
            IntPtr* outEigenvalues,
            IntPtr* outEigenvectors
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_svd(
            IntPtr a,
            [MarshalAs(UnmanagedType.I1)] bool fullMatrices,
            IntPtr* outU,
            IntPtr* outS,
            IntPtr* outVt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_solve(
            IntPtr a,
            IntPtr b,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_triangular_solve(
            IntPtr a,
            IntPtr b,
            [MarshalAs(UnmanagedType.I1)] bool upper,
            [MarshalAs(UnmanagedType.I1)] bool unitDiagonal,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_inv(
            IntPtr a,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_pinv(
            IntPtr a,
            double rcond,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_det(
            IntPtr a,
            double* outDet
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_slogdet(
            IntPtr a,
            SynopSlogdetResultNative* outResult
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_matrix_norm(
            IntPtr a,
            [MarshalAs(UnmanagedType.I1)] bool hasOrd,
            double ord,
            double* outNorm
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_nuclear_norm(
            IntPtr a,
            double* outNorm
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_cond(
            IntPtr a,
            double* outCond
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_matrix_exp(
            IntPtr a,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_matrix_sqrt_spd(
            IntPtr a,
            double eps,
            IntPtr* outSqrt,
            IntPtr* outInvSqrt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_newton_schulz_orthogonalize(
            IntPtr g,
            uint steps,
            double eps,
            IntPtr* outHandle
        );

        // ============================================================================
        // 3. Krylov Iterative Solvers, Randomized Spectral Ops & Scaled/Grouped GEMM (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_solve_cg(
            IntPtr a,
            IntPtr b,
            uint maxIters,
            double rtol,
            double atol,
            IntPtr* outSolution,
            SynopKrylovStatsNative* outStats
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_solve_gmres(
            IntPtr a,
            IntPtr b,
            ushort restartM,
            uint maxIters,
            double rtol,
            IntPtr* outSolution,
            SynopKrylovStatsNative* outStats
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_randomized_svd(
            IntPtr a,
            uint targetRank,
            uint oversampling,
            uint powerIterations,
            ulong seed,
            IntPtr* outU,
            IntPtr* outS,
            IntPtr* outVt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_hutchinson_trace(
            IntPtr a,
            uint numSamples,
            ulong seed,
            double* outTrace
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_scaled_mm(
            IntPtr a,
            IntPtr b,
            float scaleA,
            float scaleB,
            byte* outDtypeCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_linalg_grouped_mm(
            IntPtr xPacked,
            IntPtr* expertWeights,
            nuint numExperts,
            uint* groupEnds,
            nuint numGroups,
            [MarshalAs(UnmanagedType.I1)] bool transposeW,
            IntPtr* outHandle
        );

        // ============================================================================
        // 4. Sparse Matrices: CSR / COO / CSC / BSR (24 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_from_dense(
            IntPtr dense,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sparse_csr_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_shape(
            IntPtr handle,
            nuint* outRows,
            nuint* outCols
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_nnz(
            IntPtr handle,
            nuint* outNnz
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_transpose(
            IntPtr handle,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_to_csc(
            IntPtr handle,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_spmm(
            IntPtr handle,
            IntPtr rhs,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_spmv(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csr_sddmm(
            IntPtr handle,
            IntPtr lhs,
            IntPtr rhs,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_coo_new(
            nuint rows,
            nuint cols,
            int* rowIndices,
            int* colIndices,
            float* values,
            nuint nnz,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sparse_coo_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_coo_shape(
            IntPtr handle,
            nuint* outRows,
            nuint* outCols
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_coo_nnz(
            IntPtr handle,
            nuint* outNnz
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_coo_to_csr(
            IntPtr handle,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csc_from_csr(
            IntPtr csr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sparse_csc_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csc_shape(
            IntPtr handle,
            nuint* outRows,
            nuint* outCols
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csc_nnz(
            IntPtr handle,
            nuint* outNnz
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_csc_spmm(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_bsr_new(
            nuint blockRows,
            nuint blockCols,
            nuint blockR,
            nuint blockC,
            uint* rowPtr,
            nuint rowPtrLen,
            uint* colIdx,
            nuint colIdxLen,
            float* blocks,
            nuint blocksLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_sparse_bsr_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_bsr_shape(
            IntPtr handle,
            nuint* outRows,
            nuint* outCols
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_bsr_nnz(
            IntPtr handle,
            nuint* outNnz
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_sparse_bsr_spmm(
            IntPtr handle,
            IntPtr x,
            IntPtr* outHandle
        );

        // ============================================================================
        // 5. Spatial & Graph Primitives (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_knn_search(
            IntPtr points,
            IntPtr queries,
            uint k,
            uint* outIndices,
            float* outDistsSq,
            nuint cap,
            nuint* outTotal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_radius_search(
            IntPtr points,
            IntPtr queries,
            float radius,
            SynopRadiusNeighborNative* outNeighbors,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_ball_query(
            IntPtr points,
            IntPtr queries,
            float radius,
            uint maxSamples,
            uint* outIndices,
            nuint cap,
            nuint* outTotal
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_farthest_point_sampling(
            IntPtr points,
            uint numSamples,
            uint startIdx,
            uint* outIndices,
            nuint cap,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_scatter_reduce(
            IntPtr src,
            uint* dstIndices,
            nuint edgeCount,
            uint numDst,
            byte* reduceCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_spatial_scatter_softmax(
            IntPtr edgeLogits,
            uint* dstIndices,
            nuint edgeCount,
            uint numDst,
            IntPtr* outHandle
        );

        // ============================================================================
        // 6. Full 45-Symbol Backend Catalog (1 symbol)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_tensor_backend_catalog(
            SynopTensorBackendCatalogNative* outCatalog
        );
    }
}
