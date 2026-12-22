using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 1.5: `synop-dist` POD Structs (exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 28-byte C99 POD matching SynopDistRuntimeCatalog (SYNOP_STATIC_ASSERT == 28).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopDistRuntimeCatalogNative
    {
        public uint PubUseSymbolCount;
        public int NcclSplitNocolor;
        public uint NcclUniqueIdBytes;
        public uint NcclVtableBytes;
        public uint ReduceOpCount;
        public uint ParallelismModeCount;
        public byte NcclAvailable;
        public fixed byte Pad0[3];
    }

    /// <summary>
    /// Stage 2 Layer 1.5 P/Invoke declarations over Pure C99 `synop_c_dist.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-dist` (50 C99 functions, 10 opaque handles, 1 POD struct) with strictly
    /// blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsDist
    {
        static NativeMethodsDist()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. N-D DeviceMesh (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_new(
            uint* meshShape,
            byte** dimNames,
            nuint ndim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_device_mesh_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_ndim(
            IntPtr handle,
            uint* outNdim
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_world_size(
            IntPtr handle,
            uint* outWorldSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_dim_size(
            IntPtr handle,
            byte* dimName,
            uint* outSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_coord_of(
            IntPtr handle,
            uint globalRank,
            uint* outCoords,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_global_rank_at(
            IntPtr handle,
            uint* coords,
            nuint ndim,
            uint* outRank
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_device_mesh_axis_group_ranks(
            IntPtr handle,
            byte* dimName,
            uint* outFlatRanks,
            nuint cap,
            nuint* outNumGroups,
            nuint* outGroupSize
        );

        // ============================================================================
        // 2. Placement (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_placement_shard(
            uint dim,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_placement_replicate(IntPtr* outHandle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_placement_partial(
            byte* reduceOpCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_placement_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_placement_kind(
            IntPtr handle,
            uint* outKind
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_placement_shard_dim(
            IntPtr handle,
            uint* outDim,
            byte* outIsShard
        );

        // ============================================================================
        // 3. DTensor (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_distribute_dtensor(
            IntPtr mesh,
            IntPtr globalTensor,
            IntPtr* placements,
            nuint numPlacements,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_dtensor_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_dtensor_local_bytes_per_rank(
            IntPtr handle,
            ulong* outBytes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_dtensor_shard_count(
            IntPtr handle,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_dtensor_local_shard_at(
            IntPtr handle,
            nuint rankIdx,
            IntPtr* outTensor
        );

        // ============================================================================
        // 4. Tensor Parallelism: Colwise / Rowwise / TP MLP (11 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_colwise_linear_from_full_weight(
            IntPtr mesh,
            byte* tpDimName,
            float* wFull,
            nuint wLen,
            uint outFeatures,
            uint inFeatures,
            [MarshalAs(UnmanagedType.I1)] bool sequenceParallelInput,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_colwise_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_colwise_linear_out_features_local(
            IntPtr handle,
            uint* outFeatures
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_colwise_linear_forward(
            IntPtr handle,
            IntPtr* inputs,
            nuint count,
            IntPtr* outTensors
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_rowwise_linear_from_full_weight(
            IntPtr mesh,
            byte* tpDimName,
            float* wFull,
            nuint wLen,
            uint outFeatures,
            uint inFeatures,
            [MarshalAs(UnmanagedType.I1)] bool sequenceParallelOutput,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_rowwise_linear_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_rowwise_linear_in_features_local(
            IntPtr handle,
            uint* outFeatures
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_rowwise_linear_forward(
            IntPtr handle,
            IntPtr* shardedInputs,
            nuint count,
            IntPtr* outTensors
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_tp_mlp_from_full_weights(
            IntPtr mesh,
            byte* tpDimName,
            float* w1Full,
            nuint w1Len,
            float* w2Full,
            nuint w2Len,
            uint hiddenDim,
            uint ffnDim,
            [MarshalAs(UnmanagedType.I1)] bool sequenceParallel,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_tp_mlp_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_tp_mlp_forward(
            IntPtr handle,
            IntPtr* inputs,
            nuint count,
            IntPtr* outTensors
        );

        // ============================================================================
        // 5. FSDP2 / 2D HSDP (7 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fully_shard_config_new(
            [MarshalAs(UnmanagedType.I1)] bool reshardAfterForward,
            [MarshalAs(UnmanagedType.I1)] bool cpuOffload,
            [MarshalAs(UnmanagedType.I1)] bool coalesceAllGather,
            [MarshalAs(UnmanagedType.I1)] bool coalesceReduceScatter,
            uint prefetchDepth,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_fully_shard_config_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fully_sharded_model_new(
            IntPtr mesh,
            IntPtr rootCfg,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_fully_sharded_model_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fully_sharded_model_shard_mlp_unit(
            IntPtr handle,
            byte* nameCstr,
            uint hiddenDim,
            uint ffnDim,
            float* w1Init,
            nuint w1Len,
            float* w2Init,
            nuint w2Len,
            IntPtr cfg
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fully_sharded_model_num_units(
            IntPtr handle,
            uint* outUnits
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fully_sharded_model_is_hsdp_2d(
            IntPtr handle,
            byte* outIsHsdp
        );

        // ============================================================================
        // 6. Legacy 1D DDP & FSDP (4 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_ddp_group_new(
            uint worldSize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_ddp_group_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_ddp_group_sync_gradients(
            IntPtr handle,
            IntPtr* perRankGrads,
            nuint count,
            IntPtr* outSynced
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_fsdp_shard_all_gather(
            uint worldSize,
            long* fullDims,
            nuint rank,
            float* initData,
            nuint dataLen,
            IntPtr* outGathered,
            nuint outCap
        );

        // ============================================================================
        // 7. 1F1B Pipeline Schedule & MagiSparse Context Parallelism (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_pipeline_1f1b_schedule_len(
            uint numStages,
            uint numMicrobatches,
            uint stageIdx,
            nuint* outLen,
            nuint* outPeakInFlight
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_plan_magisparse_cp(
            uint* docLengths,
            nuint numDocs,
            uint chunkSize,
            uint cpSize,
            byte* policyCstr,
            uint ranksPerNode,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_dist_magisparse_plan_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_magisparse_plan_cp_size(
            IntPtr handle,
            uint* outCpSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_magisparse_plan_total_tokens(
            IntPtr handle,
            uint* outTotalTokens
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_magisparse_plan_flop_imbalance_ratio(
            IntPtr handle,
            double* outRatio
        );

        // ============================================================================
        // 8. NCCL Runtime Probe & 53-Symbol Runtime Catalog (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        [return: MarshalAs(UnmanagedType.I1)]
        internal static extern bool synop_dist_nccl_available();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int synop_dist_nccl_split_nocolor();

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_runtime_catalog(SynopDistRuntimeCatalogNative* outCatalog);

        // ============================================================================
        // 9. Next-Gen LLM, Domain & Auto-Sharding Parallelism (5 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_zero_bubble_pp_bubble_fraction(
            uint numStages,
            uint numMicrobatches,
            uint variant,
            double* outBubble
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_dualpipe_bubble_fraction(
            uint numStages,
            uint numMicrobatches,
            double* outBubble
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_interleaved_1f1b_bubble_fraction(
            uint numStages,
            uint numMicrobatches,
            uint numVirtualChunks,
            double* outBubble
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_zigzag_chunk_pair(
            uint rankPos,
            uint cpSize,
            uint* outEarly,
            uint* outLate
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_dist_auto_sharding_dp_tp_mlp_comm_bytes(
            uint dp,
            uint tp,
            uint batch,
            uint dModel,
            uint dFf,
            ulong* outCommBytes,
            uint* outInsertions
        );
    }
}
