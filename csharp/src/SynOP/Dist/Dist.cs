using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Dist
{
    /// <summary>Strongly-typed placement discriminant matching `SYNOP_PLACEMENT_*`.</summary>
    public enum PlacementKind : uint
    {
        Shard = 0u,
        Replicate = 1u,
        Partial = 2u,
    }

    /// <summary>Managed summary of `SynopDistRuntimeCatalog` (28-byte C99 POD).</summary>
    public readonly struct DistRuntimeCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly int NcclSplitNocolor;
        public readonly uint NcclUniqueIdBytes;
        public readonly uint NcclVtableBytes;
        public readonly uint ReduceOpCount;
        public readonly uint ParallelismModeCount;
        public readonly bool NcclAvailable;

        internal DistRuntimeCatalog(SynopDistRuntimeCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            NcclSplitNocolor = raw.NcclSplitNocolor;
            NcclUniqueIdBytes = raw.NcclUniqueIdBytes;
            NcclVtableBytes = raw.NcclVtableBytes;
            ReduceOpCount = raw.ReduceOpCount;
            ParallelismModeCount = raw.ParallelismModeCount;
            NcclAvailable = raw.NcclAvailable != 0;
        }
    }

    /// <summary>Summary returned by `DistRuntime.Pipeline1F1BScheduleLen`.</summary>
    public readonly struct PipelineScheduleSummary
    {
        public readonly nuint ActionCount;
        public readonly nuint PeakInFlight;

        public PipelineScheduleSummary(nuint actionCount, nuint peakInFlight)
        {
            ActionCount = actionCount;
            PeakInFlight = peakInFlight;
        }
    }

    // ============================================================================
    // 1. N-D DeviceMesh
    // ============================================================================

    public sealed class DeviceMesh : IDisposable
    {
        private IntPtr _handle;

        internal DeviceMesh(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DeviceMesh()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_device_mesh_free(h);
            }
        }

        public static unsafe SynopResult<DeviceMesh> Create(
            ReadOnlySpan<uint> meshShape,
            ReadOnlySpan<string> dimNames)
        {
            if (meshShape.Length != dimNames.Length)
            {
                return SynopResult<DeviceMesh>.Err(
                    SynopStatus.ErrInvalidArg,
                    "DeviceMesh meshShape and dimNames length mismatch"
                );
            }

            int ndim = dimNames.Length;
            GCHandle[] pinnedNames = ndim > 0 ? new GCHandle[ndim] : Array.Empty<GCHandle>();
            IntPtr[] namePtrs = ndim > 0 ? new IntPtr[ndim] : Array.Empty<IntPtr>();
            int pinnedCount = 0;

            try
            {
                for (int i = 0; i < ndim; i++)
                {
                    if (dimNames[i] == null)
                    {
                        return SynopResult<DeviceMesh>.Err(
                            SynopStatus.ErrNullPointer,
                            "dimNames element is null"
                        );
                    }
                    int byteCount = Encoding.UTF8.GetByteCount(dimNames[i]);
                    byte[] utf8 = new byte[byteCount + 1];
                    NativeMethodsFoundation.WriteUtf8NullTerminated(dimNames[i], utf8);
                    pinnedNames[i] = GCHandle.Alloc(utf8, GCHandleType.Pinned);
                    pinnedCount++;
                    namePtrs[i] = pinnedNames[i].AddrOfPinnedObject();
                }

                IntPtr raw = IntPtr.Zero;
                fixed (uint* pShape = meshShape)
                fixed (IntPtr* pNames = namePtrs)
                {
                    uint st = NativeMethodsDist.synop_dist_device_mesh_new(
                        pShape,
                        ndim > 0 ? (byte**)pNames : null,
                        (nuint)ndim,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<DeviceMesh>.Ok(new DeviceMesh(raw))
                        : SynopResult<DeviceMesh>.FromLastError(st);
                }
            }
            finally
            {
                for (int i = 0; i < pinnedCount; i++)
                {
                    if (pinnedNames[i].IsAllocated)
                    {
                        pinnedNames[i].Free();
                    }
                }
            }
        }

        public unsafe SynopResult<uint> Ndim()
        {
            uint n = 0;
            uint st = NativeMethodsDist.synop_dist_device_mesh_ndim(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> WorldSize()
        {
            uint w = 0;
            uint st = NativeMethodsDist.synop_dist_device_mesh_world_size(_handle, &w);
            return st == 0u ? SynopResult<uint>.Ok(w) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> DimSize(string dimName)
        {
            if (dimName == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "dimName is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(dimName);
            Span<byte> buf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dimName, buf);

            uint sz = 0;
            fixed (byte* pName = buf)
            {
                uint st = NativeMethodsDist.synop_dist_device_mesh_dim_size(_handle, pName, &sz);
                return st == 0u ? SynopResult<uint>.Ok(sz) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint[]> CoordOf(uint globalRank)
        {
            nuint len = 0;
            uint st = NativeMethodsDist.synop_dist_device_mesh_coord_of(_handle, globalRank, null, 0, &len);
            if (st != 0u) return SynopResult<uint[]>.FromLastError(st);

            int count = checked((int)len);
            uint[] coords = count > 0 ? new uint[count] : Array.Empty<uint>();
            if (count > 0)
            {
                fixed (uint* pCoords = coords)
                {
                    st = NativeMethodsDist.synop_dist_device_mesh_coord_of(
                        _handle, globalRank, pCoords, (nuint)count, &len
                    );
                    if (st != 0u) return SynopResult<uint[]>.FromLastError(st);
                }
                if ((int)len != count)
                {
                    Array.Resize(ref coords, checked((int)len));
                }
            }
            return SynopResult<uint[]>.Ok(coords);
        }

        public unsafe SynopResult<uint> GlobalRankAt(ReadOnlySpan<uint> coords)
        {
            uint rank = 0;
            fixed (uint* pCoords = coords)
            {
                uint st = NativeMethodsDist.synop_dist_device_mesh_global_rank_at(
                    _handle, pCoords, (nuint)coords.Length, &rank
                );
                return st == 0u ? SynopResult<uint>.Ok(rank) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint[][]> AxisGroupRanks(string dimName)
        {
            if (dimName == null)
            {
                return SynopResult<uint[][]>.Err(SynopStatus.ErrNullPointer, "dimName is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(dimName);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dimName, nameBuf);

            nuint numGroups = 0;
            nuint groupSize = 0;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsDist.synop_dist_device_mesh_axis_group_ranks(
                    _handle, pName, null, 0, &numGroups, &groupSize
                );
                if (st != 0u) return SynopResult<uint[][]>.FromLastError(st);

                int gCount = checked((int)numGroups);
                int gSize = checked((int)groupSize);
                int total = checked(gCount * gSize);
                uint[] flat = total > 0 ? new uint[total] : Array.Empty<uint>();
                if (total > 0)
                {
                    fixed (uint* pFlat = flat)
                    {
                        st = NativeMethodsDist.synop_dist_device_mesh_axis_group_ranks(
                            _handle, pName, pFlat, (nuint)total, &numGroups, &groupSize
                        );
                        if (st != 0u) return SynopResult<uint[][]>.FromLastError(st);
                    }
                }

                uint[][] groups = new uint[gCount][];
                for (int g = 0; g < gCount; g++)
                {
                    uint[] row = new uint[gSize];
                    Array.Copy(flat, g * gSize, row, 0, gSize);
                    groups[g] = row;
                }
                return SynopResult<uint[][]>.Ok(groups);
            }
        }
    }

    // ============================================================================
    // 2. Placement
    // ============================================================================

    public sealed class Placement : IDisposable
    {
        private IntPtr _handle;

        internal Placement(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~Placement()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_placement_free(h);
            }
        }

        public static unsafe SynopResult<Placement> Shard(uint dim)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_placement_shard(dim, &raw);
            return st == 0u
                ? SynopResult<Placement>.Ok(new Placement(raw))
                : SynopResult<Placement>.FromLastError(st);
        }

        public static unsafe SynopResult<Placement> Replicate()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_placement_replicate(&raw);
            return st == 0u
                ? SynopResult<Placement>.Ok(new Placement(raw))
                : SynopResult<Placement>.FromLastError(st);
        }

        public static unsafe SynopResult<Placement> Partial(string? reduceOp = "sum")
        {
            bool hasOp = reduceOp != null && reduceOp.Length > 0;
            int byteCount = hasOp ? Encoding.UTF8.GetByteCount(reduceOp!) : 0;
            Span<byte> buf = byteCount < 64 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            if (hasOp)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(reduceOp!, buf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pOp = buf)
            {
                uint st = NativeMethodsDist.synop_dist_placement_partial(hasOp ? pOp : null, &raw);
                return st == 0u
                    ? SynopResult<Placement>.Ok(new Placement(raw))
                    : SynopResult<Placement>.FromLastError(st);
            }
        }

        public unsafe SynopResult<PlacementKind> Kind()
        {
            uint k = 0;
            uint st = NativeMethodsDist.synop_dist_placement_kind(_handle, &k);
            return st == 0u
                ? SynopResult<PlacementKind>.Ok((PlacementKind)k)
                : SynopResult<PlacementKind>.FromLastError(st);
        }

        public unsafe SynopResult<uint?> ShardDim()
        {
            uint d = 0;
            byte isShard = 0;
            uint st = NativeMethodsDist.synop_dist_placement_shard_dim(_handle, &d, &isShard);
            if (st != 0u) return SynopResult<uint?>.FromLastError(st);
            return SynopResult<uint?>.Ok(isShard != 0 ? (uint?)d : null);
        }
    }

    // ============================================================================
    // 3. DTensor
    // ============================================================================

    public sealed class DTensor : IDisposable
    {
        private IntPtr _handle;

        internal DTensor(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DTensor()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_dtensor_free(h);
            }
        }

        public static unsafe SynopResult<DTensor> Distribute(
            DeviceMesh mesh,
            Tensor globalTensor,
            ReadOnlySpan<Placement> placements)
        {
            if (mesh == null)
            {
                return SynopResult<DTensor>.Err(SynopStatus.ErrNullPointer, "mesh is null");
            }
            if (globalTensor == null)
            {
                return SynopResult<DTensor>.Err(SynopStatus.ErrNullPointer, "globalTensor is null");
            }

            int count = placements.Length;
            Span<IntPtr> rawPlacements = count <= 16 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawPlacements[i] = placements[i] != null ? placements[i].RawHandle : IntPtr.Zero;
            }

            IntPtr raw = IntPtr.Zero;
            fixed (IntPtr* pPlacements = rawPlacements)
            {
                uint st = NativeMethodsDist.synop_dist_distribute_dtensor(
                    mesh.RawHandle,
                    globalTensor.RawHandle,
                    pPlacements,
                    (nuint)count,
                    &raw
                );
                return st == 0u
                    ? SynopResult<DTensor>.Ok(new DTensor(raw))
                    : SynopResult<DTensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<ulong> LocalBytesPerRank()
        {
            ulong bytes = 0;
            uint st = NativeMethodsDist.synop_dist_dtensor_local_bytes_per_rank(_handle, &bytes);
            return st == 0u ? SynopResult<ulong>.Ok(bytes) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> ShardCount()
        {
            nuint count = 0;
            uint st = NativeMethodsDist.synop_dist_dtensor_shard_count(_handle, &count);
            return st == 0u ? SynopResult<nuint>.Ok(count) : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> LocalShardAt(nuint rankIdx)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_dtensor_local_shard_at(_handle, rankIdx, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 4. Tensor Parallelism: Colwise / Rowwise / TP MLP
    // ============================================================================

    public sealed class ColwiseParallelLinear : IDisposable
    {
        private IntPtr _handle;

        internal ColwiseParallelLinear(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~ColwiseParallelLinear()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_colwise_linear_free(h);
            }
        }

        public static unsafe SynopResult<ColwiseParallelLinear> FromFullWeight(
            DeviceMesh mesh,
            string tpDimName,
            ReadOnlySpan<float> wFull,
            uint outFeatures,
            uint inFeatures,
            bool sequenceParallelInput = false)
        {
            if (mesh == null)
            {
                return SynopResult<ColwiseParallelLinear>.Err(SynopStatus.ErrNullPointer, "mesh is null");
            }
            if (tpDimName == null)
            {
                return SynopResult<ColwiseParallelLinear>.Err(SynopStatus.ErrNullPointer, "tpDimName is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(tpDimName);
            Span<byte> dimBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(tpDimName, dimBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pDim = dimBuf)
            fixed (float* pW = wFull)
            {
                uint st = NativeMethodsDist.synop_dist_colwise_linear_from_full_weight(
                    mesh.RawHandle,
                    pDim,
                    pW,
                    (nuint)wFull.Length,
                    outFeatures,
                    inFeatures,
                    sequenceParallelInput,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ColwiseParallelLinear>.Ok(new ColwiseParallelLinear(raw))
                    : SynopResult<ColwiseParallelLinear>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> OutFeaturesLocal()
        {
            uint n = 0;
            uint st = NativeMethodsDist.synop_dist_colwise_linear_out_features_local(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor[]> Forward(ReadOnlySpan<Tensor> inputs)
        {
            int count = inputs.Length;
            Span<IntPtr> rawIn = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawIn[i] = inputs[i] != null ? inputs[i].RawHandle : IntPtr.Zero;
                rawOut[i] = IntPtr.Zero;
            }

            fixed (IntPtr* pIn = rawIn)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsDist.synop_dist_colwise_linear_forward(
                    _handle, pIn, (nuint)count, pOut
                );
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }

            Tensor[] outs = new Tensor[count];
            for (int i = 0; i < count; i++)
            {
                outs[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(outs);
        }
    }

    public sealed class RowwiseParallelLinear : IDisposable
    {
        private IntPtr _handle;

        internal RowwiseParallelLinear(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~RowwiseParallelLinear()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_rowwise_linear_free(h);
            }
        }

        public static unsafe SynopResult<RowwiseParallelLinear> FromFullWeight(
            DeviceMesh mesh,
            string tpDimName,
            ReadOnlySpan<float> wFull,
            uint outFeatures,
            uint inFeatures,
            bool sequenceParallelOutput = false)
        {
            if (mesh == null)
            {
                return SynopResult<RowwiseParallelLinear>.Err(SynopStatus.ErrNullPointer, "mesh is null");
            }
            if (tpDimName == null)
            {
                return SynopResult<RowwiseParallelLinear>.Err(SynopStatus.ErrNullPointer, "tpDimName is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(tpDimName);
            Span<byte> dimBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(tpDimName, dimBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pDim = dimBuf)
            fixed (float* pW = wFull)
            {
                uint st = NativeMethodsDist.synop_dist_rowwise_linear_from_full_weight(
                    mesh.RawHandle,
                    pDim,
                    pW,
                    (nuint)wFull.Length,
                    outFeatures,
                    inFeatures,
                    sequenceParallelOutput,
                    &raw
                );
                return st == 0u
                    ? SynopResult<RowwiseParallelLinear>.Ok(new RowwiseParallelLinear(raw))
                    : SynopResult<RowwiseParallelLinear>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> InFeaturesLocal()
        {
            uint n = 0;
            uint st = NativeMethodsDist.synop_dist_rowwise_linear_in_features_local(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor[]> Forward(ReadOnlySpan<Tensor> shardedInputs)
        {
            int count = shardedInputs.Length;
            Span<IntPtr> rawIn = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawIn[i] = shardedInputs[i] != null ? shardedInputs[i].RawHandle : IntPtr.Zero;
                rawOut[i] = IntPtr.Zero;
            }

            fixed (IntPtr* pIn = rawIn)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsDist.synop_dist_rowwise_linear_forward(
                    _handle, pIn, (nuint)count, pOut
                );
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }

            Tensor[] outs = new Tensor[count];
            for (int i = 0; i < count; i++)
            {
                outs[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(outs);
        }
    }

    public sealed class TensorParallelMlp : IDisposable
    {
        private IntPtr _handle;

        internal TensorParallelMlp(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~TensorParallelMlp()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_tp_mlp_free(h);
            }
        }

        public static unsafe SynopResult<TensorParallelMlp> FromFullWeights(
            DeviceMesh mesh,
            string tpDimName,
            ReadOnlySpan<float> w1Full,
            ReadOnlySpan<float> w2Full,
            uint hiddenDim,
            uint ffnDim,
            bool sequenceParallel = false)
        {
            if (mesh == null)
            {
                return SynopResult<TensorParallelMlp>.Err(SynopStatus.ErrNullPointer, "mesh is null");
            }
            if (tpDimName == null)
            {
                return SynopResult<TensorParallelMlp>.Err(SynopStatus.ErrNullPointer, "tpDimName is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(tpDimName);
            Span<byte> dimBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(tpDimName, dimBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pDim = dimBuf)
            fixed (float* pW1 = w1Full)
            fixed (float* pW2 = w2Full)
            {
                uint st = NativeMethodsDist.synop_dist_tp_mlp_from_full_weights(
                    mesh.RawHandle,
                    pDim,
                    pW1,
                    (nuint)w1Full.Length,
                    pW2,
                    (nuint)w2Full.Length,
                    hiddenDim,
                    ffnDim,
                    sequenceParallel,
                    &raw
                );
                return st == 0u
                    ? SynopResult<TensorParallelMlp>.Ok(new TensorParallelMlp(raw))
                    : SynopResult<TensorParallelMlp>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor[]> Forward(ReadOnlySpan<Tensor> inputs)
        {
            int count = inputs.Length;
            Span<IntPtr> rawIn = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawIn[i] = inputs[i] != null ? inputs[i].RawHandle : IntPtr.Zero;
                rawOut[i] = IntPtr.Zero;
            }

            fixed (IntPtr* pIn = rawIn)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsDist.synop_dist_tp_mlp_forward(
                    _handle, pIn, (nuint)count, pOut
                );
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }

            Tensor[] outs = new Tensor[count];
            for (int i = 0; i < count; i++)
            {
                outs[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(outs);
        }
    }

    // ============================================================================
    // 5. FSDP2 / 2D HSDP
    // ============================================================================

    public sealed class FullyShardConfig : IDisposable
    {
        private IntPtr _handle;

        internal FullyShardConfig(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~FullyShardConfig()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_fully_shard_config_free(h);
            }
        }

        public static unsafe SynopResult<FullyShardConfig> Create(
            bool reshardAfterForward = true,
            bool cpuOffload = false,
            bool coalesceAllGather = true,
            bool coalesceReduceScatter = true,
            uint prefetchDepth = 1u)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_fully_shard_config_new(
                reshardAfterForward,
                cpuOffload,
                coalesceAllGather,
                coalesceReduceScatter,
                prefetchDepth,
                &raw
            );
            return st == 0u
                ? SynopResult<FullyShardConfig>.Ok(new FullyShardConfig(raw))
                : SynopResult<FullyShardConfig>.FromLastError(st);
        }
    }

    public sealed class FullyShardedModel : IDisposable
    {
        private IntPtr _handle;

        internal FullyShardedModel(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~FullyShardedModel()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_fully_sharded_model_free(h);
            }
        }

        public static unsafe SynopResult<FullyShardedModel> Create(
            DeviceMesh mesh,
            FullyShardConfig rootConfig)
        {
            if (mesh == null)
            {
                return SynopResult<FullyShardedModel>.Err(SynopStatus.ErrNullPointer, "mesh is null");
            }
            if (rootConfig == null)
            {
                return SynopResult<FullyShardedModel>.Err(SynopStatus.ErrNullPointer, "rootConfig is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_fully_sharded_model_new(
                mesh.RawHandle, rootConfig.RawHandle, &raw
            );
            return st == 0u
                ? SynopResult<FullyShardedModel>.Ok(new FullyShardedModel(raw))
                : SynopResult<FullyShardedModel>.FromLastError(st);
        }

        public unsafe SynopUnitResult ShardMlpUnit(
            string name,
            uint hiddenDim,
            uint ffnDim,
            ReadOnlySpan<float> w1Init,
            ReadOnlySpan<float> w2Init,
            FullyShardConfig config)
        {
            if (name == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "name is null"));
            }
            if (config == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "config is null"));
            }

            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            fixed (byte* pName = nameBuf)
            fixed (float* pW1 = w1Init)
            fixed (float* pW2 = w2Init)
            {
                uint st = NativeMethodsDist.synop_dist_fully_sharded_model_shard_mlp_unit(
                    _handle,
                    pName,
                    hiddenDim,
                    ffnDim,
                    pW1,
                    (nuint)w1Init.Length,
                    pW2,
                    (nuint)w2Init.Length,
                    config.RawHandle
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> NumUnits()
        {
            uint n = 0;
            uint st = NativeMethodsDist.synop_dist_fully_sharded_model_num_units(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsHsdp2D()
        {
            byte v = 0;
            uint st = NativeMethodsDist.synop_dist_fully_sharded_model_is_hsdp_2d(_handle, &v);
            return st == 0u ? SynopResult<bool>.Ok(v != 0) : SynopResult<bool>.FromLastError(st);
        }
    }

    // ============================================================================
    // 6. Legacy 1D DDP & MagiSparse Context Parallelism
    // ============================================================================

    public sealed class DdpGroup : IDisposable
    {
        private IntPtr _handle;

        internal DdpGroup(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~DdpGroup()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_ddp_group_free(h);
            }
        }

        public static unsafe SynopResult<DdpGroup> Create(uint worldSize)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsDist.synop_dist_ddp_group_new(worldSize, &raw);
            return st == 0u
                ? SynopResult<DdpGroup>.Ok(new DdpGroup(raw))
                : SynopResult<DdpGroup>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor[]> SyncGradients(ReadOnlySpan<Tensor> perRankGrads)
        {
            int count = perRankGrads.Length;
            Span<IntPtr> rawIn = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawIn[i] = perRankGrads[i] != null ? perRankGrads[i].RawHandle : IntPtr.Zero;
                rawOut[i] = IntPtr.Zero;
            }

            fixed (IntPtr* pIn = rawIn)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsDist.synop_dist_ddp_group_sync_gradients(
                    _handle, pIn, (nuint)count, pOut
                );
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }

            Tensor[] outs = new Tensor[count];
            for (int i = 0; i < count; i++)
            {
                outs[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(outs);
        }
    }

    public sealed class MagiSparsePlan : IDisposable
    {
        private IntPtr _handle;

        internal MagiSparsePlan(IntPtr rawHandle)
        {
            _handle = rawHandle;
        }

        public bool IsValid => _handle != IntPtr.Zero;
        internal IntPtr RawHandle => _handle;

        public void Dispose()
        {
            ReleaseInternal();
            GC.SuppressFinalize(this);
        }

        ~MagiSparsePlan()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsDist.synop_dist_magisparse_plan_free(h);
            }
        }

        public static unsafe SynopResult<MagiSparsePlan> Plan(
            ReadOnlySpan<uint> docLengths,
            uint chunkSize,
            uint cpSize,
            string? policy = "min_heap",
            uint ranksPerNode = 1u)
        {
            bool hasPolicy = policy != null && policy.Length > 0;
            int byteCount = hasPolicy ? Encoding.UTF8.GetByteCount(policy!) : 0;
            Span<byte> polBuf = byteCount < 128 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            if (hasPolicy)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(policy!, polBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (uint* pDocs = docLengths)
            fixed (byte* pPol = polBuf)
            {
                uint st = NativeMethodsDist.synop_dist_plan_magisparse_cp(
                    pDocs,
                    (nuint)docLengths.Length,
                    chunkSize,
                    cpSize,
                    hasPolicy ? pPol : null,
                    ranksPerNode,
                    &raw
                );
                return st == 0u
                    ? SynopResult<MagiSparsePlan>.Ok(new MagiSparsePlan(raw))
                    : SynopResult<MagiSparsePlan>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> CpSize()
        {
            uint v = 0;
            uint st = NativeMethodsDist.synop_dist_magisparse_plan_cp_size(_handle, &v);
            return st == 0u ? SynopResult<uint>.Ok(v) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> TotalTokens()
        {
            uint v = 0;
            uint st = NativeMethodsDist.synop_dist_magisparse_plan_total_tokens(_handle, &v);
            return st == 0u ? SynopResult<uint>.Ok(v) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<double> FlopImbalanceRatio()
        {
            double r = 0.0;
            uint st = NativeMethodsDist.synop_dist_magisparse_plan_flop_imbalance_ratio(_handle, &r);
            return st == 0u ? SynopResult<double>.Ok(r) : SynopResult<double>.FromLastError(st);
        }
    }

    // ============================================================================
    // 7. Top-Level Free Functions & 53-Symbol Runtime Catalog
    // ============================================================================

    public static class DistRuntime
    {
        public static unsafe SynopResult<PipelineScheduleSummary> Pipeline1F1BScheduleLen(
            uint numStages,
            uint numMicrobatches,
            uint stageIdx)
        {
            nuint actionCount = 0;
            nuint peakInFlight = 0;
            uint st = NativeMethodsDist.synop_dist_pipeline_1f1b_schedule_len(
                numStages, numMicrobatches, stageIdx, &actionCount, &peakInFlight
            );
            return st == 0u
                ? SynopResult<PipelineScheduleSummary>.Ok(new PipelineScheduleSummary(actionCount, peakInFlight))
                : SynopResult<PipelineScheduleSummary>.FromLastError(st);
        }

        public static unsafe SynopResult<Tensor[]> FsdpShardAllGather(
            uint worldSize,
            ReadOnlySpan<long> fullDims,
            ReadOnlySpan<float> initData)
        {
            int count = checked((int)worldSize);
            Span<IntPtr> rawOut = count <= 32 ? stackalloc IntPtr[count] : new IntPtr[count];
            for (int i = 0; i < count; i++)
            {
                rawOut[i] = IntPtr.Zero;
            }

            fixed (long* pDims = fullDims)
            fixed (float* pData = initData)
            fixed (IntPtr* pOut = rawOut)
            {
                uint st = NativeMethodsDist.synop_dist_fsdp_shard_all_gather(
                    worldSize,
                    pDims,
                    (nuint)fullDims.Length,
                    pData,
                    (nuint)initData.Length,
                    pOut,
                    (nuint)count
                );
                if (st != 0u) return SynopResult<Tensor[]>.FromLastError(st);
            }

            Tensor[] outs = new Tensor[count];
            for (int i = 0; i < count; i++)
            {
                outs[i] = new Tensor(rawOut[i]);
            }
            return SynopResult<Tensor[]>.Ok(outs);
        }

        public static bool NcclAvailable() => NativeMethodsDist.synop_dist_nccl_available();

        public static int NcclSplitNocolor() => NativeMethodsDist.synop_dist_nccl_split_nocolor();

        public static unsafe SynopResult<DistRuntimeCatalog> RuntimeCatalog()
        {
            SynopDistRuntimeCatalogNative raw = default;
            uint st = NativeMethodsDist.synop_dist_runtime_catalog(&raw);
            return st == 0u
                ? SynopResult<DistRuntimeCatalog>.Ok(new DistRuntimeCatalog(raw))
                : SynopResult<DistRuntimeCatalog>.FromLastError(st);
        }
    }
}
