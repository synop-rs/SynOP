using System;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Linalg
{
    // ========================================================================
    // Managed Immutable Value Structs Mirroring Layer 2 `synop-tensor` PODs
    // ========================================================================

    /// <summary>Managed snapshot of `SynopTensorMetaInfo` (184B C99 POD).</summary>
    public readonly struct TensorMetaInfo
    {
        public readonly long[] Dims;
        public readonly long[] Strides;
        public readonly ulong Numel;
        public readonly ulong ByteOffset;
        public readonly ulong ByteLen;
        public readonly uint Rank;
        public readonly uint Flags;
        public readonly bool IsContiguous;
        public readonly bool IsConjugated;
        public readonly bool IsNegated;
        public readonly string StorageFormat;

        internal unsafe TensorMetaInfo(SynopTensorMetaInfoNative* raw)
        {
            uint rank = raw->Rank <= 5u ? raw->Rank : 5u;
            Rank = rank;
            long[] dims = new long[rank];
            long[] strides = new long[rank];
            for (int i = 0; i < (int)rank; i++)
            {
                dims[i] = raw->Dims[i];
                strides[i] = raw->Strides[i];
            }
            Dims = dims;
            Strides = strides;
            Numel = raw->Numel;
            ByteOffset = raw->ByteOffset;
            ByteLen = raw->ByteLen;
            Flags = raw->Flags;
            IsContiguous = raw->IsContiguous != 0;
            IsConjugated = raw->IsConjugated != 0;
            IsNegated = raw->IsNegated != 0;
            StorageFormat = NativeMethodsFoundation.DecodeFixedUtf8(raw->StorageFormat, 64);
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopLinalgTelemetryInfo` (24B C99 POD).</summary>
    public readonly struct LinalgTelemetryInfo
    {
        public readonly ulong CusolverHandleCreates;
        public readonly ulong CusolverSvdCalls;
        public readonly ulong GpuKrylovKernelLaunches;

        internal LinalgTelemetryInfo(SynopLinalgTelemetryInfoNative raw)
        {
            CusolverHandleCreates = raw.CusolverHandleCreates;
            CusolverSvdCalls = raw.CusolverSvdCalls;
            GpuKrylovKernelLaunches = raw.GpuKrylovKernelLaunches;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopSlogdetResult` (16B C99 POD).</summary>
    public readonly struct SlogdetResult
    {
        public readonly double Sign;
        public readonly double Logabsdet;

        internal SlogdetResult(SynopSlogdetResultNative raw)
        {
            Sign = raw.Sign;
            Logabsdet = raw.Logabsdet;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopKrylovStats` (16B C99 POD).</summary>
    public readonly struct KrylovStats
    {
        public readonly double RelResidual;
        public readonly uint Iterations;

        internal KrylovStats(SynopKrylovStatsNative raw)
        {
            RelResidual = raw.RelResidual;
            Iterations = raw.Iterations;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopRadiusNeighbor` (16B C99 POD).</summary>
    public readonly struct RadiusNeighbor
    {
        public readonly uint QueryIdx;
        public readonly uint PointIdx;
        public readonly double Dist;

        internal RadiusNeighbor(SynopRadiusNeighborNative raw)
        {
            QueryIdx = raw.QueryIdx;
            PointIdx = raw.PointIdx;
            Dist = raw.Dist;
        }
    }

    /// <summary>Zero-GC managed snapshot of `SynopTensorBackendCatalog` (48B C99 POD).</summary>
    public readonly struct TensorBackendCatalog
    {
        public readonly ulong CusolverHandleCreates;
        public readonly ulong CusolverSvdCalls;
        public readonly ulong GpuKrylovKernelLaunches;
        public readonly uint CusolverVtableBytes;
        public readonly uint CsrDeviceBuffersBytes;
        public readonly uint InlineShapeStridesBytes;
        public readonly uint TensorMetaBytes;
        public readonly uint PubUseSymbolCount;
        public readonly bool LinalgBackendsRegistered;
        public readonly bool SparseSpatialBackendsRegistered;

        internal TensorBackendCatalog(SynopTensorBackendCatalogNative raw)
        {
            CusolverHandleCreates = raw.CusolverHandleCreates;
            CusolverSvdCalls = raw.CusolverSvdCalls;
            GpuKrylovKernelLaunches = raw.GpuKrylovKernelLaunches;
            CusolverVtableBytes = raw.CusolverVtableBytes;
            CsrDeviceBuffersBytes = raw.CsrDeviceBuffersBytes;
            InlineShapeStridesBytes = raw.InlineShapeStridesBytes;
            TensorMetaBytes = raw.TensorMetaBytes;
            PubUseSymbolCount = raw.PubUseSymbolCount;
            LinalgBackendsRegistered = raw.LinalgBackendsRegistered != 0;
            SparseSpatialBackendsRegistered = raw.SparseSpatialBackendsRegistered != 0;
        }
    }

    /// <summary>Parsed einsum specification summary.</summary>
    public readonly struct EinsumSpecSummary
    {
        public readonly string OutputSubscripts;
        public readonly nuint InputCount;

        public EinsumSpecSummary(string outputSubscripts, nuint inputCount)
        {
            OutputSubscripts = outputSubscripts ?? string.Empty;
            InputCount = inputCount;
        }
    }

    /// <summary>K-nearest-neighbor spatial query result.</summary>
    public readonly struct KnnResult
    {
        public readonly uint[] Indices;
        public readonly float[] DistsSq;
        public readonly nuint NumQueries;
        public readonly uint K;

        public KnnResult(uint[] indices, float[] distsSq, nuint numQueries, uint k)
        {
            Indices = indices;
            DistsSq = distsSq;
            NumQueries = numQueries;
            K = k;
        }
    }

    // ========================================================================
    // Disposable Result Bundles Owning Output Tensor Handles
    // ========================================================================

    /// <summary>LU factorization output owning `L` and `U` tensors, pivot permutation `P`, and sign.</summary>
    public sealed class LuResult : IDisposable
    {
        public Tensor L { get; }
        public Tensor U { get; }
        public uint[] P { get; }
        public double Sign { get; }

        public LuResult(Tensor l, Tensor u, uint[] p, double sign)
        {
            L = l;
            U = u;
            P = p;
            Sign = sign;
        }

        public void Dispose()
        {
            L.Dispose();
            U.Dispose();
        }
    }

    /// <summary>QR factorization output owning `Q` and `R` tensors.</summary>
    public sealed class QrResult : IDisposable
    {
        public Tensor Q { get; }
        public Tensor R { get; }

        public QrResult(Tensor q, Tensor r)
        {
            Q = q;
            R = r;
        }

        public void Dispose()
        {
            Q.Dispose();
            R.Dispose();
        }
    }

    /// <summary>Symmetric eigendecomposition output owning `Eigenvalues` and `Eigenvectors` tensors.</summary>
    public sealed class EighResult : IDisposable
    {
        public Tensor Eigenvalues { get; }
        public Tensor Eigenvectors { get; }

        public EighResult(Tensor eigenvalues, Tensor eigenvectors)
        {
            Eigenvalues = eigenvalues;
            Eigenvectors = eigenvectors;
        }

        public void Dispose()
        {
            Eigenvalues.Dispose();
            Eigenvectors.Dispose();
        }
    }

    /// <summary>Singular value decomposition output owning `U`, `S`, and `Vt` tensors.</summary>
    public sealed class SvdResult : IDisposable
    {
        public Tensor U { get; }
        public Tensor S { get; }
        public Tensor Vt { get; }

        public SvdResult(Tensor u, Tensor s, Tensor vt)
        {
            U = u;
            S = s;
            Vt = vt;
        }

        public void Dispose()
        {
            U.Dispose();
            S.Dispose();
            Vt.Dispose();
        }
    }

    /// <summary>SPD matrix square root output owning `Sqrt` and `InvSqrt` tensors.</summary>
    public sealed class MatrixSqrtResult : IDisposable
    {
        public Tensor Sqrt { get; }
        public Tensor InvSqrt { get; }

        public MatrixSqrtResult(Tensor sqrt, Tensor invSqrt)
        {
            Sqrt = sqrt;
            InvSqrt = invSqrt;
        }

        public void Dispose()
        {
            Sqrt.Dispose();
            InvSqrt.Dispose();
        }
    }

    /// <summary>Krylov iterative solver output owning `Solution` tensor plus convergence statistics.</summary>
    public sealed class KrylovResult : IDisposable
    {
        public Tensor Solution { get; }
        public uint Iterations { get; }
        public double RelResidual { get; }

        public KrylovResult(Tensor solution, uint iterations, double relResidual)
        {
            Solution = solution;
            Iterations = iterations;
            RelResidual = relResidual;
        }

        public void Dispose()
        {
            Solution.Dispose();
        }
    }

    // ========================================================================
    // Deterministic IDisposable Sparse Matrix Handles (CSR / CSC / COO / BSR)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopCscMatrixHandle`.</summary>
    public sealed class CscMatrix : IDisposable
    {
        private IntPtr _handle;

        internal CscMatrix(IntPtr rawHandle)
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

        ~CscMatrix()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsTensor.synop_sparse_csc_free(h);
            }
        }

        public static unsafe SynopResult<CscMatrix> FromCsr(CsrMatrix csr)
        {
            if (csr == null)
            {
                return SynopResult<CscMatrix>.Err(SynopStatus.ErrNullPointer, "csr is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csc_from_csr(csr.RawHandle, &raw);
            return st == 0u
                ? SynopResult<CscMatrix>.Ok(new CscMatrix(raw))
                : SynopResult<CscMatrix>.FromLastError(st);
        }

        public unsafe SynopResult<(nuint Rows, nuint Cols)> Shape()
        {
            nuint rows = 0;
            nuint cols = 0;
            uint st = NativeMethodsTensor.synop_sparse_csc_shape(_handle, &rows, &cols);
            return st == 0u
                ? SynopResult<(nuint Rows, nuint Cols)>.Ok((rows, cols))
                : SynopResult<(nuint Rows, nuint Cols)>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Nnz()
        {
            nuint n = 0;
            uint st = NativeMethodsTensor.synop_sparse_csc_nnz(_handle, &n);
            return st == 0u
                ? SynopResult<nuint>.Ok(n)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SpMM(Tensor x)
        {
            if (x == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csc_spmm(_handle, x.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopCsrMatrixHandle`.</summary>
    public sealed class CsrMatrix : IDisposable
    {
        private IntPtr _handle;

        internal CsrMatrix(IntPtr rawHandle)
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

        ~CsrMatrix()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsTensor.synop_sparse_csr_free(h);
            }
        }

        public static unsafe SynopResult<CsrMatrix> FromDense(Tensor dense, float eps = 0.0f)
        {
            if (dense == null)
            {
                return SynopResult<CsrMatrix>.Err(SynopStatus.ErrNullPointer, "dense is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_from_dense(dense.RawHandle, eps, &raw);
            return st == 0u
                ? SynopResult<CsrMatrix>.Ok(new CsrMatrix(raw))
                : SynopResult<CsrMatrix>.FromLastError(st);
        }

        public unsafe SynopResult<(nuint Rows, nuint Cols)> Shape()
        {
            nuint rows = 0;
            nuint cols = 0;
            uint st = NativeMethodsTensor.synop_sparse_csr_shape(_handle, &rows, &cols);
            return st == 0u
                ? SynopResult<(nuint Rows, nuint Cols)>.Ok((rows, cols))
                : SynopResult<(nuint Rows, nuint Cols)>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Nnz()
        {
            nuint n = 0;
            uint st = NativeMethodsTensor.synop_sparse_csr_nnz(_handle, &n);
            return st == 0u
                ? SynopResult<nuint>.Ok(n)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<CsrMatrix> Transpose()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_transpose(_handle, &raw);
            return st == 0u
                ? SynopResult<CsrMatrix>.Ok(new CsrMatrix(raw))
                : SynopResult<CsrMatrix>.FromLastError(st);
        }

        public unsafe SynopResult<CscMatrix> ToCsc()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_to_csc(_handle, &raw);
            return st == 0u
                ? SynopResult<CscMatrix>.Ok(new CscMatrix(raw))
                : SynopResult<CscMatrix>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SpMM(Tensor rhs)
        {
            if (rhs == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "rhs is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_spmm(_handle, rhs.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SpMV(Tensor x)
        {
            if (x == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_spmv(_handle, x.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public unsafe SynopResult<CsrMatrix> Sddmm(Tensor lhs, Tensor rhs)
        {
            if (lhs == null)
            {
                return SynopResult<CsrMatrix>.Err(SynopStatus.ErrNullPointer, "lhs is null");
            }
            if (rhs == null)
            {
                return SynopResult<CsrMatrix>.Err(SynopStatus.ErrNullPointer, "rhs is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_csr_sddmm(_handle, lhs.RawHandle, rhs.RawHandle, &raw);
            return st == 0u
                ? SynopResult<CsrMatrix>.Ok(new CsrMatrix(raw))
                : SynopResult<CsrMatrix>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopCooMatrixHandle`.</summary>
    public sealed class CooMatrix : IDisposable
    {
        private IntPtr _handle;

        internal CooMatrix(IntPtr rawHandle)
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

        ~CooMatrix()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsTensor.synop_sparse_coo_free(h);
            }
        }

        public static unsafe SynopResult<CooMatrix> Create(
            nuint rows,
            nuint cols,
            ReadOnlySpan<int> rowIndices,
            ReadOnlySpan<int> colIndices,
            ReadOnlySpan<float> values)
        {
            if (rowIndices.Length != colIndices.Length || rowIndices.Length != values.Length)
            {
                return SynopResult<CooMatrix>.Err(
                    SynopStatus.ErrInvalidArg,
                    "COO triplet slice length mismatch"
                );
            }
            IntPtr raw = IntPtr.Zero;
            fixed (int* pRow = rowIndices)
            fixed (int* pCol = colIndices)
            fixed (float* pVal = values)
            {
                uint st = NativeMethodsTensor.synop_sparse_coo_new(
                    rows,
                    cols,
                    pRow,
                    pCol,
                    pVal,
                    (nuint)values.Length,
                    &raw
                );
                return st == 0u
                    ? SynopResult<CooMatrix>.Ok(new CooMatrix(raw))
                    : SynopResult<CooMatrix>.FromLastError(st);
            }
        }

        public unsafe SynopResult<(nuint Rows, nuint Cols)> Shape()
        {
            nuint rows = 0;
            nuint cols = 0;
            uint st = NativeMethodsTensor.synop_sparse_coo_shape(_handle, &rows, &cols);
            return st == 0u
                ? SynopResult<(nuint Rows, nuint Cols)>.Ok((rows, cols))
                : SynopResult<(nuint Rows, nuint Cols)>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Nnz()
        {
            nuint n = 0;
            uint st = NativeMethodsTensor.synop_sparse_coo_nnz(_handle, &n);
            return st == 0u
                ? SynopResult<nuint>.Ok(n)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<CsrMatrix> ToCsr()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_coo_to_csr(_handle, &raw);
            return st == 0u
                ? SynopResult<CsrMatrix>.Ok(new CsrMatrix(raw))
                : SynopResult<CsrMatrix>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning Rust's opaque 8-byte `SynopBsrMatrixHandle`.</summary>
    public sealed class BsrMatrix : IDisposable
    {
        private IntPtr _handle;

        internal BsrMatrix(IntPtr rawHandle)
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

        ~BsrMatrix()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsTensor.synop_sparse_bsr_free(h);
            }
        }

        public static unsafe SynopResult<BsrMatrix> Create(
            nuint blockRows,
            nuint blockCols,
            nuint blockR,
            nuint blockC,
            ReadOnlySpan<uint> rowPtr,
            ReadOnlySpan<uint> colIdx,
            ReadOnlySpan<float> blocks)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pRowPtr = rowPtr)
            fixed (uint* pColIdx = colIdx)
            fixed (float* pBlocks = blocks)
            {
                uint st = NativeMethodsTensor.synop_sparse_bsr_new(
                    blockRows,
                    blockCols,
                    blockR,
                    blockC,
                    pRowPtr,
                    (nuint)rowPtr.Length,
                    pColIdx,
                    (nuint)colIdx.Length,
                    pBlocks,
                    (nuint)blocks.Length,
                    &raw
                );
                return st == 0u
                    ? SynopResult<BsrMatrix>.Ok(new BsrMatrix(raw))
                    : SynopResult<BsrMatrix>.FromLastError(st);
            }
        }

        public unsafe SynopResult<(nuint Rows, nuint Cols)> Shape()
        {
            nuint rows = 0;
            nuint cols = 0;
            uint st = NativeMethodsTensor.synop_sparse_bsr_shape(_handle, &rows, &cols);
            return st == 0u
                ? SynopResult<(nuint Rows, nuint Cols)>.Ok((rows, cols))
                : SynopResult<(nuint Rows, nuint Cols)>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> Nnz()
        {
            nuint n = 0;
            uint st = NativeMethodsTensor.synop_sparse_bsr_nnz(_handle, &n);
            return st == 0u
                ? SynopResult<nuint>.Ok(n)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> SpMM(Tensor x)
        {
            if (x == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "x is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_sparse_bsr_spmm(_handle, x.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ========================================================================
    // Static Layer 2 Linear Algebra, Einsum, Meta & Spectral Facade
    // ========================================================================

    /// <summary>
    /// Managed zero-exception facade over SynOP Layer 2 linear algebra, einsum,
    /// tensor metadata, Krylov solvers, randomized spectral ops, and scaled/grouped GEMM.
    /// </summary>
    public static class SynopLinalg
    {
        // ---- 1. Einsum & Meta ----

        public static unsafe SynopResult<Tensor> Einsum(string equation, ReadOnlySpan<Tensor> operands)
        {
            if (equation == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "equation is null");
            }

            int eqBytes = Encoding.UTF8.GetByteCount(equation);
            Span<byte> eqBuf = eqBytes < 256 ? stackalloc byte[eqBytes + 1] : new byte[eqBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(equation, eqBuf);

            int count = operands.Length;
            Span<IntPtr> rawHandles = count <= 16 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawHandles[i] = operands[i] != null ? operands[i].RawHandle : IntPtr.Zero;
            }

            IntPtr outRaw = IntPtr.Zero;
            fixed (byte* pEq = eqBuf)
            fixed (IntPtr* pOps = rawHandles)
            {
                uint st = NativeMethodsTensor.synop_tensor_einsum(pEq, pOps, (nuint)count, &outRaw);
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(outRaw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<EinsumSpecSummary> ParseEinsumSpec(
            string equation,
            ReadOnlySpan<uint> operandRanks)
        {
            if (equation == null)
            {
                return SynopResult<EinsumSpecSummary>.Err(SynopStatus.ErrNullPointer, "equation is null");
            }

            int eqBytes = Encoding.UTF8.GetByteCount(equation);
            Span<byte> eqBuf = eqBytes < 256 ? stackalloc byte[eqBytes + 1] : new byte[eqBytes + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(equation, eqBuf);

            fixed (byte* pEq = eqBuf)
            fixed (uint* pRanks = operandRanks)
            {
                nuint outLen = 0;
                nuint inputCount = 0;
                uint st = NativeMethodsTensor.synop_tensor_parse_einsum_spec(
                    pEq,
                    pRanks,
                    (nuint)operandRanks.Length,
                    null,
                    0,
                    &outLen,
                    &inputCount
                );
                if (st != 0u)
                {
                    return SynopResult<EinsumSpecSummary>.FromLastError(st);
                }

                int cap = checked((int)outLen + 1);
                Span<byte> outBuf = cap <= 256 ? stackalloc byte[cap] : new byte[cap];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsTensor.synop_tensor_parse_einsum_spec(
                        pEq,
                        pRanks,
                        (nuint)operandRanks.Length,
                        pOut,
                        (nuint)cap,
                        &outLen,
                        &inputCount
                    );
                    if (st != 0u)
                    {
                        return SynopResult<EinsumSpecSummary>.FromLastError(st);
                    }
                    string subscripts = outLen > 0
                        ? Encoding.UTF8.GetString(pOut, checked((int)outLen))
                        : string.Empty;
                    return SynopResult<EinsumSpecSummary>.Ok(new EinsumSpecSummary(subscripts, inputCount));
                }
            }
        }

        public static unsafe SynopResult<TensorMetaInfo> MetaInfo(Tensor x)
        {
            if (x == null)
            {
                return SynopResult<TensorMetaInfo>.Err(SynopStatus.ErrNullPointer, "x is null");
            }
            SynopTensorMetaInfoNative raw = default;
            uint st = NativeMethodsTensor.synop_tensor_meta_info(x.RawHandle, &raw);
            return st == 0u
                ? SynopResult<TensorMetaInfo>.Ok(new TensorMetaInfo(&raw))
                : SynopResult<TensorMetaInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<LinalgTelemetryInfo> TelemetryCounters()
        {
            SynopLinalgTelemetryInfoNative raw = default;
            uint st = NativeMethodsTensor.synop_linalg_telemetry_counters(&raw);
            return st == 0u
                ? SynopResult<LinalgTelemetryInfo>.Ok(new LinalgTelemetryInfo(raw))
                : SynopResult<LinalgTelemetryInfo>.FromLastError(st);
        }

        // ---- 2. Exact Linear Algebra ----

        public static unsafe SynopResult<Tensor> Cholesky(Tensor a, bool upper = false)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_cholesky(a.RawHandle, upper, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<LuResult> Lu(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<LuResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            SynopResult<long[]> shpRes = a.Shape();
            if (shpRes.IsErr)
            {
                return SynopResult<LuResult>.Err(shpRes.Error);
            }
            long[] shp = shpRes.Value;
            int pCap = (shp.Length > 0 && shp[0] > 0) ? checked((int)shp[0]) : 0;
            uint[] p = pCap > 0 ? new uint[pCap] : Array.Empty<uint>();
            nuint pLen = 0;
            double sign = 1.0;
            IntPtr lRaw = IntPtr.Zero;
            IntPtr uRaw = IntPtr.Zero;
            fixed (uint* pPtr = p)
            {
                uint st = NativeMethodsTensor.synop_linalg_lu(
                    a.RawHandle,
                    &lRaw,
                    &uRaw,
                    pCap > 0 ? pPtr : null,
                    (nuint)pCap,
                    &pLen,
                    &sign
                );
                if (st != 0u)
                {
                    return SynopResult<LuResult>.FromLastError(st);
                }
            }
            int actualLen = checked((int)pLen);
            if (actualLen != p.Length)
            {
                uint[] resized = new uint[actualLen];
                Array.Copy(p, resized, actualLen);
                p = resized;
            }
            return SynopResult<LuResult>.Ok(new LuResult(new Tensor(lRaw), new Tensor(uRaw), p, sign));
        }

        public static unsafe SynopResult<QrResult> Qr(Tensor a, bool fullMatrices = false)
        {
            if (a == null)
            {
                return SynopResult<QrResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr qRaw = IntPtr.Zero;
            IntPtr rRaw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_qr(a.RawHandle, fullMatrices, &qRaw, &rRaw);
            return st == 0u
                ? SynopResult<QrResult>.Ok(new QrResult(new Tensor(qRaw), new Tensor(rRaw)))
                : SynopResult<QrResult>.FromLastError(st);
        }

        public static unsafe SynopResult<EighResult> Eigh(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<EighResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr valRaw = IntPtr.Zero;
            IntPtr vecRaw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_eigh(a.RawHandle, &valRaw, &vecRaw);
            return st == 0u
                ? SynopResult<EighResult>.Ok(new EighResult(new Tensor(valRaw), new Tensor(vecRaw)))
                : SynopResult<EighResult>.FromLastError(st);
        }

        public static unsafe SynopResult<SvdResult> Svd(Tensor a, bool fullMatrices = false)
        {
            if (a == null)
            {
                return SynopResult<SvdResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr uRaw = IntPtr.Zero;
            IntPtr sRaw = IntPtr.Zero;
            IntPtr vtRaw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_svd(a.RawHandle, fullMatrices, &uRaw, &sRaw, &vtRaw);
            return st == 0u
                ? SynopResult<SvdResult>.Ok(new SvdResult(new Tensor(uRaw), new Tensor(sRaw), new Tensor(vtRaw)))
                : SynopResult<SvdResult>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Solve(Tensor a, Tensor b)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            if (b == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_solve(a.RawHandle, b.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> TriangularSolve(
            Tensor a,
            Tensor b,
            bool upper = false,
            bool unitDiagonal = false)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            if (b == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_triangular_solve(
                a.RawHandle,
                b.RawHandle,
                upper,
                unitDiagonal,
                &raw
            );
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Inv(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_inv(a.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> Pinv(Tensor a, double rcond = 1e-6)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_pinv(a.RawHandle, rcond, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<double> Det(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            double val = 0.0;
            uint st = NativeMethodsTensor.synop_linalg_det(a.RawHandle, &val);
            return st == 0u
                ? SynopResult<double>.Ok(val)
                : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<SlogdetResult> Slogdet(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<SlogdetResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            SynopSlogdetResultNative raw = default;
            uint st = NativeMethodsTensor.synop_linalg_slogdet(a.RawHandle, &raw);
            return st == 0u
                ? SynopResult<SlogdetResult>.Ok(new SlogdetResult(raw))
                : SynopResult<SlogdetResult>.FromLastError(st);
        }

        public static unsafe SynopResult<double> MatrixNorm(Tensor a, double? ord = null)
        {
            if (a == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            double val = 0.0;
            uint st = NativeMethodsTensor.synop_linalg_matrix_norm(
                a.RawHandle,
                ord.HasValue,
                ord ?? 0.0,
                &val
            );
            return st == 0u
                ? SynopResult<double>.Ok(val)
                : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<double> NuclearNorm(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            double val = 0.0;
            uint st = NativeMethodsTensor.synop_linalg_nuclear_norm(a.RawHandle, &val);
            return st == 0u
                ? SynopResult<double>.Ok(val)
                : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<double> Cond(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            double val = 0.0;
            uint st = NativeMethodsTensor.synop_linalg_cond(a.RawHandle, &val);
            return st == 0u
                ? SynopResult<double>.Ok(val)
                : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> MatrixExp(Tensor a)
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_matrix_exp(a.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        public static unsafe SynopResult<MatrixSqrtResult> MatrixSqrtSpd(Tensor a, double eps = 1e-12)
        {
            if (a == null)
            {
                return SynopResult<MatrixSqrtResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr sqrtRaw = IntPtr.Zero;
            IntPtr invSqrtRaw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_matrix_sqrt_spd(a.RawHandle, eps, &sqrtRaw, &invSqrtRaw);
            return st == 0u
                ? SynopResult<MatrixSqrtResult>.Ok(new MatrixSqrtResult(new Tensor(sqrtRaw), new Tensor(invSqrtRaw)))
                : SynopResult<MatrixSqrtResult>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> NewtonSchulzOrthogonalize(
            Tensor g,
            uint steps = 5u,
            double eps = 1e-7)
        {
            if (g == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "g is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_newton_schulz_orthogonalize(g.RawHandle, steps, eps, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }

        // ---- 3. Krylov Iterative Solvers, Randomized Spectral & Scaled/Grouped GEMM ----

        public static unsafe SynopResult<KrylovResult> SolveCg(
            Tensor a,
            Tensor b,
            uint maxIters = 200u,
            double rtol = 1e-6,
            double atol = 1e-8)
        {
            if (a == null)
            {
                return SynopResult<KrylovResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            if (b == null)
            {
                return SynopResult<KrylovResult>.Err(SynopStatus.ErrNullPointer, "b is null");
            }
            IntPtr solRaw = IntPtr.Zero;
            SynopKrylovStatsNative stats = default;
            uint st = NativeMethodsTensor.synop_linalg_solve_cg(
                a.RawHandle,
                b.RawHandle,
                maxIters,
                rtol,
                atol,
                &solRaw,
                &stats
            );
            return st == 0u
                ? SynopResult<KrylovResult>.Ok(new KrylovResult(new Tensor(solRaw), stats.Iterations, stats.RelResidual))
                : SynopResult<KrylovResult>.FromLastError(st);
        }

        public static unsafe SynopResult<KrylovResult> SolveGmres(
            Tensor a,
            Tensor b,
            ushort restartM = 32,
            uint maxIters = 200u,
            double rtol = 1e-6)
        {
            if (a == null)
            {
                return SynopResult<KrylovResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            if (b == null)
            {
                return SynopResult<KrylovResult>.Err(SynopStatus.ErrNullPointer, "b is null");
            }
            IntPtr solRaw = IntPtr.Zero;
            SynopKrylovStatsNative stats = default;
            uint st = NativeMethodsTensor.synop_linalg_solve_gmres(
                a.RawHandle,
                b.RawHandle,
                restartM,
                maxIters,
                rtol,
                &solRaw,
                &stats
            );
            return st == 0u
                ? SynopResult<KrylovResult>.Ok(new KrylovResult(new Tensor(solRaw), stats.Iterations, stats.RelResidual))
                : SynopResult<KrylovResult>.FromLastError(st);
        }

        public static unsafe SynopResult<SvdResult> RandomizedSvd(
            Tensor a,
            uint targetRank,
            uint oversampling = 8u,
            uint powerIterations = 2u,
            ulong seed = 42UL)
        {
            if (a == null)
            {
                return SynopResult<SvdResult>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            IntPtr uRaw = IntPtr.Zero;
            IntPtr sRaw = IntPtr.Zero;
            IntPtr vtRaw = IntPtr.Zero;
            uint st = NativeMethodsTensor.synop_linalg_randomized_svd(
                a.RawHandle,
                targetRank,
                oversampling,
                powerIterations,
                seed,
                &uRaw,
                &sRaw,
                &vtRaw
            );
            return st == 0u
                ? SynopResult<SvdResult>.Ok(new SvdResult(new Tensor(uRaw), new Tensor(sRaw), new Tensor(vtRaw)))
                : SynopResult<SvdResult>.FromLastError(st);
        }

        public static unsafe SynopResult<double> HutchinsonTrace(
            Tensor a,
            uint numSamples = 64u,
            ulong seed = 42UL)
        {
            if (a == null)
            {
                return SynopResult<double>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            double trace = 0.0;
            uint st = NativeMethodsTensor.synop_linalg_hutchinson_trace(a.RawHandle, numSamples, seed, &trace);
            return st == 0u
                ? SynopResult<double>.Ok(trace)
                : SynopResult<double>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor> ScaledMm(
            Tensor a,
            Tensor b,
            float scaleA = 1.0f,
            float scaleB = 1.0f,
            string? outDtype = "f32")
        {
            if (a == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "a is null");
            }
            if (b == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "b is null");
            }

            bool hasDtype = !string.IsNullOrEmpty(outDtype);
            int dtBytes = hasDtype ? Encoding.UTF8.GetByteCount(outDtype!) + 1 : 0;
            Span<byte> dtBuf = dtBytes <= 64 ? stackalloc byte[dtBytes] : new byte[dtBytes];
            if (hasDtype)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(outDtype!, dtBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsTensor.synop_linalg_scaled_mm(
                    a.RawHandle,
                    b.RawHandle,
                    scaleA,
                    scaleB,
                    hasDtype ? pDt : null,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> GroupedMm(
            Tensor xPacked,
            ReadOnlySpan<Tensor> expertWeights,
            ReadOnlySpan<uint> groupEnds,
            bool transposeW = false)
        {
            if (xPacked == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "xPacked is null");
            }

            int numExperts = expertWeights.Length;
            Span<IntPtr> rawWeights = numExperts <= 64 ? stackalloc IntPtr[numExperts] : new IntPtr[numExperts];
            for (int i = 0; i < numExperts; i++)
            {
                rawWeights[i] = expertWeights[i] != null ? expertWeights[i].RawHandle : IntPtr.Zero;
            }

            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pWeights = rawWeights)
            fixed (uint* pEnds = groupEnds)
            {
                uint st = NativeMethodsTensor.synop_linalg_grouped_mm(
                    xPacked.RawHandle,
                    pWeights,
                    (nuint)numExperts,
                    pEnds,
                    (nuint)groupEnds.Length,
                    transposeW,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }

        // ---- 4. Backend Catalog ----

        public static unsafe SynopResult<TensorBackendCatalog> BackendCatalog()
        {
            SynopTensorBackendCatalogNative raw = default;
            uint st = NativeMethodsTensor.synop_tensor_backend_catalog(&raw);
            return st == 0u
                ? SynopResult<TensorBackendCatalog>.Ok(new TensorBackendCatalog(raw))
                : SynopResult<TensorBackendCatalog>.FromLastError(st);
        }
    }

    // ========================================================================
    // Static Layer 2 Spatial & Graph Primitives Facade
    // ========================================================================

    /// <summary>
    /// Managed zero-exception facade over SynOP Layer 2 spatial &amp; graph primitives:
    /// KNN search, radius search, ball query, farthest-point sampling, scatter reduce, and scatter softmax.
    /// </summary>
    public static class SynopSpatial
    {
        public static unsafe SynopResult<KnnResult> KnnSearch(Tensor points, Tensor queries, uint k)
        {
            if (points == null)
            {
                return SynopResult<KnnResult>.Err(SynopStatus.ErrNullPointer, "points is null");
            }
            if (queries == null)
            {
                return SynopResult<KnnResult>.Err(SynopStatus.ErrNullPointer, "queries is null");
            }

            nuint total = 0;
            uint st = NativeMethodsTensor.synop_spatial_knn_search(
                points.RawHandle,
                queries.RawHandle,
                k,
                null,
                null,
                0,
                &total
            );
            if (st != 0u)
            {
                return SynopResult<KnnResult>.FromLastError(st);
            }

            int n = checked((int)total);
            uint[] indices = n > 0 ? new uint[n] : Array.Empty<uint>();
            float[] distsSq = n > 0 ? new float[n] : Array.Empty<float>();
            if (n > 0)
            {
                fixed (uint* pIdx = indices)
                fixed (float* pDist = distsSq)
                {
                    st = NativeMethodsTensor.synop_spatial_knn_search(
                        points.RawHandle,
                        queries.RawHandle,
                        k,
                        pIdx,
                        pDist,
                        total,
                        &total
                    );
                    if (st != 0u)
                    {
                        return SynopResult<KnnResult>.FromLastError(st);
                    }
                }
            }

            nuint numQueries = k > 0u ? total / k : 0;
            return SynopResult<KnnResult>.Ok(new KnnResult(indices, distsSq, numQueries, k));
        }

        public static unsafe SynopResult<RadiusNeighbor[]> RadiusSearch(
            Tensor points,
            Tensor queries,
            float radius)
        {
            if (points == null)
            {
                return SynopResult<RadiusNeighbor[]>.Err(SynopStatus.ErrNullPointer, "points is null");
            }
            if (queries == null)
            {
                return SynopResult<RadiusNeighbor[]>.Err(SynopStatus.ErrNullPointer, "queries is null");
            }

            nuint count = 0;
            uint st = NativeMethodsTensor.synop_spatial_radius_search(
                points.RawHandle,
                queries.RawHandle,
                radius,
                null,
                0,
                &count
            );
            if (st != 0u)
            {
                return SynopResult<RadiusNeighbor[]>.FromLastError(st);
            }

            int n = checked((int)count);
            if (n == 0)
            {
                return SynopResult<RadiusNeighbor[]>.Ok(Array.Empty<RadiusNeighbor>());
            }

            SynopRadiusNeighborNative[] raw = new SynopRadiusNeighborNative[n];
            fixed (SynopRadiusNeighborNative* pRaw = raw)
            {
                st = NativeMethodsTensor.synop_spatial_radius_search(
                    points.RawHandle,
                    queries.RawHandle,
                    radius,
                    pRaw,
                    (nuint)n,
                    &count
                );
                if (st != 0u)
                {
                    return SynopResult<RadiusNeighbor[]>.FromLastError(st);
                }
            }

            int actual = checked((int)count);
            RadiusNeighbor[] result = new RadiusNeighbor[actual];
            for (int i = 0; i < actual; i++)
            {
                result[i] = new RadiusNeighbor(raw[i]);
            }
            return SynopResult<RadiusNeighbor[]>.Ok(result);
        }

        public static unsafe SynopResult<uint[]> BallQuery(
            Tensor points,
            Tensor queries,
            float radius,
            uint maxSamples)
        {
            if (points == null)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "points is null");
            }
            if (queries == null)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "queries is null");
            }

            nuint total = 0;
            uint st = NativeMethodsTensor.synop_spatial_ball_query(
                points.RawHandle,
                queries.RawHandle,
                radius,
                maxSamples,
                null,
                0,
                &total
            );
            if (st != 0u)
            {
                return SynopResult<uint[]>.FromLastError(st);
            }

            int n = checked((int)total);
            if (n == 0)
            {
                return SynopResult<uint[]>.Ok(Array.Empty<uint>());
            }

            uint[] indices = new uint[n];
            fixed (uint* pOut = indices)
            {
                st = NativeMethodsTensor.synop_spatial_ball_query(
                    points.RawHandle,
                    queries.RawHandle,
                    radius,
                    maxSamples,
                    pOut,
                    (nuint)n,
                    &total
                );
                if (st != 0u)
                {
                    return SynopResult<uint[]>.FromLastError(st);
                }
            }

            int actual = checked((int)total);
            if (actual != indices.Length)
            {
                uint[] resized = new uint[actual];
                Array.Copy(indices, resized, actual);
                indices = resized;
            }
            return SynopResult<uint[]>.Ok(indices);
        }

        public static unsafe SynopResult<uint[]> FarthestPointSampling(
            Tensor points,
            uint numSamples,
            uint startIdx = 0u)
        {
            if (points == null)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "points is null");
            }

            nuint count = 0;
            uint st = NativeMethodsTensor.synop_spatial_farthest_point_sampling(
                points.RawHandle,
                numSamples,
                startIdx,
                null,
                0,
                &count
            );
            if (st != 0u)
            {
                return SynopResult<uint[]>.FromLastError(st);
            }

            int n = checked((int)count);
            if (n == 0)
            {
                return SynopResult<uint[]>.Ok(Array.Empty<uint>());
            }

            uint[] indices = new uint[n];
            fixed (uint* pOut = indices)
            {
                st = NativeMethodsTensor.synop_spatial_farthest_point_sampling(
                    points.RawHandle,
                    numSamples,
                    startIdx,
                    pOut,
                    (nuint)n,
                    &count
                );
                if (st != 0u)
                {
                    return SynopResult<uint[]>.FromLastError(st);
                }
            }

            int actual = checked((int)count);
            if (actual != indices.Length)
            {
                uint[] resized = new uint[actual];
                Array.Copy(indices, resized, actual);
                indices = resized;
            }
            return SynopResult<uint[]>.Ok(indices);
        }

        public static unsafe SynopResult<Tensor> ScatterReduce(
            Tensor src,
            ReadOnlySpan<uint> dstIndices,
            uint numDst,
            string? reduce = "sum")
        {
            if (src == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "src is null");
            }

            bool hasReduce = !string.IsNullOrEmpty(reduce);
            int modeBytes = hasReduce ? Encoding.UTF8.GetByteCount(reduce!) + 1 : 0;
            Span<byte> modeBuf = modeBytes <= 64 ? stackalloc byte[modeBytes] : new byte[modeBytes];
            if (hasReduce)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(reduce!, modeBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (uint* pDst = dstIndices)
            fixed (byte* pMode = modeBuf)
            {
                uint st = NativeMethodsTensor.synop_spatial_scatter_reduce(
                    src.RawHandle,
                    pDst,
                    (nuint)dstIndices.Length,
                    numDst,
                    hasReduce ? pMode : null,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tensor> ScatterSoftmax(
            Tensor edgeLogits,
            ReadOnlySpan<uint> dstIndices,
            uint numDst)
        {
            if (edgeLogits == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "edgeLogits is null");
            }

            IntPtr raw = IntPtr.Zero;
            fixed (uint* pDst = dstIndices)
            {
                uint st = NativeMethodsTensor.synop_spatial_scatter_softmax(
                    edgeLogits.RawHandle,
                    pDst,
                    (nuint)dstIndices.Length,
                    numDst,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }
}
