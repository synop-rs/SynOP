using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Layer 4: `synop-model` POD Structs (12 structs, exact C99 ABI parity)
    // ============================================================================

    /// <summary>Exact 112-byte C99 POD matching SynopModelHfConfigInfo (SYNOP_STATIC_ASSERT == 112).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelHfConfigInfoNative
    {
        public double RopeTheta;
        public double RmsNormEps;
        public uint VocabSize;
        public uint HiddenSize;
        public uint IntermediateSize;
        public uint NumHiddenLayers;
        public uint NumAttentionHeads;
        public uint NumKeyValueHeads;
        public uint ArchitecturesCount;
        public uint Pad0;
        public fixed byte ModelType[64];
    }

    /// <summary>Exact 208-byte C99 POD matching SynopModelCardInfo (SYNOP_STATIC_ASSERT == 208).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelCardInfoNative
    {
        public ulong ParameterCountTotal;
        public ulong ParameterCountTiedUnique;
        public ulong TopologyFingerprint;
        public ulong CapabilitiesBits;
        public uint VocabSize;
        public uint MaxContextLen;
        public uint RuntimeSlotCount;
        public uint Pad0;
        public fixed byte ModelId[96];
        public fixed byte ArchFamily[64];
    }

    /// <summary>Exact 120-byte C99 POD matching SynopModelTopologyInfo (SYNOP_STATIC_ASSERT == 120).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelTopologyInfoNative
    {
        public ulong RoleCapabilitiesBits;
        public uint SubnetCount;
        public uint ParamCount;
        public uint EdgeCount;
        public uint PortBindingCount;
        public fixed byte ModelId[96];
    }

    /// <summary>Exact 152-byte C99 POD matching SynopModelPrecisionScopeInfo (SYNOP_STATIC_ASSERT == 152).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelPrecisionScopeInfoNative
    {
        public fixed byte ForwardDType[24];
        public fixed byte BackwardDType[24];
        public fixed byte AccumDType[24];
        public fixed byte NormAccumDType[24];
        public fixed byte SoftmaxAccumDType[24];
        public fixed byte ResidualDType[24];
        public byte AllowTf32;
        public byte AllowFp8Gemm;
        public fixed byte Pad0[6];
    }

    /// <summary>Exact 104-byte C99 POD matching SynopModelPrecisionPathInfo (SYNOP_STATIC_ASSERT == 104).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelPrecisionPathInfoNative
    {
        public fixed byte WeightFormat[48];
        public fixed byte ForwardDType[24];
        public fixed byte AccumDType[24];
        public byte Fp32CoordPinned;
        public fixed byte Pad0[7];
    }

    /// <summary>Exact 8-byte C99 POD matching SynopModelQatStePolicyInfo (SYNOP_STATIC_ASSERT == 8).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopModelQatStePolicyInfoNative
    {
        public uint SurrogateKind;
        public byte Mode;
        public byte IsDualAxis;
        public byte StochasticBwdRounding;
        public byte ClampGradOutsideRange;
    }

    /// <summary>Exact 84-byte C99 POD matching SynopModelKvCachePrecisionInfo (SYNOP_STATIC_ASSERT == 84).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelKvCachePrecisionInfoNative
    {
        public fixed byte KDType[24];
        public fixed byte VDType[24];
        public fixed byte ScaleDType[24];
        public uint QuantGroupSize;
        public byte DescaleGranularity;
        public byte KScaling;
        public byte VScaling;
        public byte AllowFp8QkGemm;
        public byte ForceFp32SoftmaxLse;
        public byte IsValid;
        public fixed byte Pad0[2];
    }

    /// <summary>Exact 112-byte C99 POD matching SynopModelModalitySpanHeaderInfo (SYNOP_STATIC_ASSERT == 112).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelModalitySpanHeaderInfoNative
    {
        public fixed byte MmHash[32];
        public uint TokenOffset;
        public uint TokenLen;
        public uint CustomModalityId;
        public byte Flags;
        public fixed byte Pad0[3];
        public fixed byte EncoderRole[32];
        public fixed byte Kind[32];
    }

    /// <summary>Exact 144-byte C99 POD matching SynopModelEncoderProjectorBridgeInfo (SYNOP_STATIC_ASSERT == 144).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelEncoderProjectorBridgeInfoNative
    {
        public uint OutputDim;
        public uint CustomModalityId;
        public byte HasProjectorRole;
        public byte RequiresFp32Coords;
        public fixed byte Pad0[6];
        public fixed byte Kind[32];
        public fixed byte EncoderRole[32];
        public fixed byte ProjectorRole[32];
        public fixed byte TargetRole[32];
    }

    /// <summary>Exact 64-byte C99 POD matching SynopModelWeightSourceInfo (SYNOP_STATIC_ASSERT == 64).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public unsafe struct SynopModelWeightSourceInfoNative
    {
        public ulong TotalBytes;
        public uint EntryCount;
        public uint Pad0;
        public fixed byte FormatFamily[48];
    }

    /// <summary>Exact 24-byte C99 POD matching SynopModelStateStampInfo (SYNOP_STATIC_ASSERT == 24).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopModelStateStampInfoNative
    {
        public ulong Epoch;
        public ulong Generation;
        public uint SlotCount;
        public uint Pad0;
    }

    /// <summary>Exact 48-byte C99 POD matching SynopModelArchitectureCatalog (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopModelArchitectureCatalogNative
    {
        public uint ExportedSymbolCount;
        public uint BuiltinRecipeCount;
        public uint QuantRecipePresetCount;
        public uint WeightSourceFormatCount;
        public uint Gpt2UnicodeVocabSize;
        public uint ModelConfigBytes;
        public uint PathPrecisionEntryBytes;
        public uint StateEpochStampBytes;
        public uint ModalityHashBytes;
        public uint ModalitySpanHeaderBytes;
        public uint WeightShardEntryBytes;
        public uint Pad0;
    }

    /// <summary>
    /// Stage 4 Layer 4 P/Invoke declarations over Pure C99 `synop_c_model.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-model` (124 / 124 functions, 12 POD structs, 19 opaque handles)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsModel
    {
        static NativeMethodsModel()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // 1. HfConfig, ArchitectureRegistry & BuiltArchitecture (25 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_hf_config_from_json(
            byte* jsonCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_hf_config_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_hf_config_info(
            IntPtr handle,
            SynopModelHfConfigInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_hf_config_architecture_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_arch_registry_with_builtins(
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_arch_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_arch_registry_recipe_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_arch_registry_supports_model_type(
            IntPtr handle,
            byte* modelTypeCstr,
            byte* outSupported
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_arch_registry_build_from_json(
            IntPtr handle,
            byte* configJsonCstr,
            ulong seed,
            IntPtr* outBuilt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_arch_registry_build_from_config(
            IntPtr handle,
            IntPtr cfg,
            ulong seed,
            IntPtr* outBuilt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_built_arch_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_family_name(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_model_type(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_card(
            IntPtr handle,
            SynopModelCardInfoNative* outCard
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_topology(
            IntPtr handle,
            SynopModelTopologyInfoNative* outTopology
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_param_path_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_canonical_param_path_at(
            IntPtr handle,
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_map_hf_key(
            IntPtr handle,
            byte* hfKeyCstr,
            byte* outBuf,
            nuint cap,
            nuint* outLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_forward(
            IntPtr handle,
            IntPtr inputTensor,
            byte* entryRoleCstr,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_precision_manager(
            IntPtr handle,
            byte* presetCstr,
            IntPtr* outMgr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_create_weight_bank(
            IntPtr handle,
            IntPtr* outBank
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_create_adapter_bank(
            IntPtr handle,
            IntPtr weightBank,
            uint maxResident,
            IntPtr* outBank
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_create_bound_runtime(
            IntPtr handle,
            IntPtr adapterBank,
            IntPtr* outRt
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_state_container(
            IntPtr handle,
            IntPtr* outState
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_built_arch_inspect_weight_source(
            IntPtr handle,
            byte* formatCstr,
            byte* rawBytes,
            nuint rawLen,
            SynopModelWeightSourceInfoNative* outInfo
        );

        // ============================================================================
        // 2. WeightBank, AdapterLayerWeights, AdapterBank & BoundModelRuntime (16 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_weight_bank_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_bank_epoch(
            IntPtr handle,
            ulong* outEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_bank_total_physical_bytes(
            IntPtr handle,
            ulong* outBytes
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_bank_verify_complete(
            IntPtr handle,
            byte* outOk
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_layer_lora(
            uint pathIndex,
            IntPtr loraA,
            IntPtr loraB,
            ushort rank,
            float alpha,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_layer_steering(
            uint pathIndex,
            IntPtr vector,
            float alpha,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_adapter_layer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_layer_apply(
            IntPtr handle,
            IntPtr baseWeight,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_adapter_bank_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_bank_adapter_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_bank_register_adapter(
            IntPtr handle,
            uint adapterId,
            byte* nameCstr,
            byte* roleCstr,
            byte* kindCstr,
            IntPtr* layers,
            nuint layerCount,
            ulong* outEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_bank_swap_active_adapter(
            IntPtr handle,
            [MarshalAs(UnmanagedType.I1)] bool hasAdapterId,
            uint adapterId,
            ulong* outEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_adapter_bank_unload_adapter(
            IntPtr handle,
            uint adapterId,
            ulong* outEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_bound_runtime_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_bound_runtime_model_id(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_bound_runtime_adapter_count(
            IntPtr handle,
            uint* outCount
        );

        // ============================================================================
        // 3. Precision SSOT (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_precision_manager_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_precision_manager_guard_epoch(
            IntPtr handle,
            ulong* outEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_precision_manager_resolve_path(
            IntPtr handle,
            uint pathIndex,
            byte* roleCstr,
            SynopModelPrecisionPathInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_precision_scope_from_dtype(
            byte* forwardDtypeCstr,
            SynopModelPrecisionScopeInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_quant_recipe_preset_count(nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_quant_recipe_preset_at(
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_qat_ste_policy_init(
            [MarshalAs(UnmanagedType.I1)] bool dualAxis,
            [MarshalAs(UnmanagedType.I1)] bool stochasticBwdRounding,
            [MarshalAs(UnmanagedType.I1)] bool clampGradOutsideRange,
            SynopModelQatStePolicyInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_kv_cache_precision_spec_validate(
            byte* kDtypeCstr,
            byte* vDtypeCstr,
            byte* scaleDtypeCstr,
            byte* descaleGranularityCstr,
            byte* kScalingCstr,
            byte* vScalingCstr,
            [MarshalAs(UnmanagedType.I1)] bool allowFp8QkGemm,
            [MarshalAs(UnmanagedType.I1)] bool forceFp32SoftmaxLse,
            ushort quantGroupSize,
            SynopModelKvCachePrecisionInfoNative* outInfo
        );

        // ============================================================================
        // 4. CoW ModelStateContainer (10 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_state_container_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_stamp(
            IntPtr handle,
            SynopModelStateStampInfoNative* outStamp
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_advance_epoch(
            IntPtr handle,
            ulong expectedEpoch,
            ulong* outNextEpoch
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_spiking(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            IntPtr membranePotential
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_world_latent(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            IntPtr latentZ,
            ulong worldStep
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_control_window(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            IntPtr obsWindow,
            IntPtr actionChunk,
            uint controlHz,
            ulong tick
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_denoising_trajectory(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            IntPtr noisyLatent,
            uint totalSteps
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_discrete_diffusion(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            uint* promptTokens,
            nuint promptLen,
            nuint genLen,
            uint maskTokenId,
            uint totalSteps,
            uint* outRemainingMasks
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_insert_calibration_stats(
            IntPtr handle,
            byte* roleCstr,
            uint slotId,
            IntPtr amaxTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_state_container_fork_branch(
            IntPtr handle,
            [MarshalAs(UnmanagedType.I1)] bool deep,
            IntPtr* outForked
        );

        // ============================================================================
        // 5. Pure-Rust Multilingual Tokenizers (16 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_from_hf_json(
            byte* jsonCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_byte_level_bpe_new(
            byte** vocabTokens,
            uint* vocabIds,
            nuint vocabLen,
            byte** mergeLefts,
            byte** mergeRights,
            nuint mergeLen,
            uint* specialIds,
            nuint specialLen,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_wordpiece_new(
            byte** vocabTokens,
            uint* vocabIds,
            nuint vocabLen,
            byte* continuingPrefixCstr,
            uint* specialIds,
            nuint specialLen,
            [MarshalAs(UnmanagedType.I1)] bool lowercase,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_unigram_new(
            byte** pieces,
            double* scores,
            nuint pieceLen,
            uint* specialIds,
            nuint specialLen,
            [MarshalAs(UnmanagedType.I1)] bool addDummyPrefix,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_tokenizer_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_algorithm_name(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_vocab_size(
            IntPtr handle,
            uint* outSize
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_token_to_id(
            IntPtr handle,
            byte* tokenCstr,
            uint* outId,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_id_to_token(
            IntPtr handle,
            uint id,
            byte* outBuf,
            nuint cap,
            nuint* outLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_is_special_token(
            IntPtr handle,
            uint id,
            byte* outIsSpecial
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_encode(
            IntPtr handle,
            byte* textCstr,
            [MarshalAs(UnmanagedType.I1)] bool addSpecialTokens,
            uint* outIds,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_decode(
            IntPtr handle,
            uint* ids,
            nuint idsLen,
            [MarshalAs(UnmanagedType.I1)] bool skipSpecialTokens,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_registry_new(
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_tokenizer_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_tokenizer_registry_load_hf_json(
            IntPtr handle,
            byte* jsonCstr,
            IntPtr* outTokenizer
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_gpt2_byte_to_unicode_at(
            byte byteVal,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        // ============================================================================
        // 6. Multimodal Routing, BLAKE2b-256, Safety Bounds & Bridges (16 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_requires_fp32_coords(
            byte* kindCstr,
            byte* outRequired
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_hash(
            byte* kindCstr,
            uint codecId,
            long* shape,
            nuint rank,
            byte* dtypeCstr,
            byte* rawBytes,
            nuint rawLen,
            byte* outDigest32
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_blake2b_256(
            byte* data,
            nuint len,
            byte* personalization16,
            byte* outDigest32
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_action_safety_bounds_new(
            float* lower,
            float* upper,
            nuint len,
            [MarshalAs(UnmanagedType.I1)] bool hasMaxAbsDelta,
            float maxAbsDelta,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_action_safety_bounds_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_action_safety_bounds_clamp(
            IntPtr handle,
            IntPtr chunk,
            float* prevAction,
            nuint prevActionLen,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_payload_new(
            byte* kindCstr,
            IntPtr primary,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_modality_payload_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_payload_validate(
            IntPtr handle,
            byte* outOk
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_payload_kind(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_codec_registry_new(
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_modality_codec_registry_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_codec_registry_register_dense_f32_input(
            IntPtr handle,
            uint id,
            byte* kindCstr,
            uint featureDim
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_codec_registry_has_input_codec(
            IntPtr handle,
            byte* kindCstr,
            byte* outHas
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_modality_span_header_init(
            uint tokenOffset,
            uint tokenLen,
            byte* encoderRoleCstr,
            byte* kindCstr,
            byte flags,
            SynopModelModalitySpanHeaderInfoNative* outInfo
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_encoder_projector_bridge_init(
            byte* kindCstr,
            byte* encoderRoleCstr,
            byte* targetRoleCstr,
            uint outputDim,
            byte* projectorRoleCstr,
            [MarshalAs(UnmanagedType.I1)] bool requiresFp32Coords,
            SynopModelEncoderProjectorBridgeInfoNative* outInfo
        );

        // ============================================================================
        // 7. PathGlobMatcher, ParamTransform, WeightKeyMapper, ShardedManifest & ModelGraphBuilder (27 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_path_glob_matcher_new(
            byte* patternCstr,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_path_glob_matcher_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_path_glob_matcher_pattern(
            IntPtr handle,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_path_glob_matcher_matches(
            IntPtr handle,
            byte* pathCstr,
            byte* outMatches
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_param_transform_weight_norm(
            IntPtr magnitudeG,
            sbyte dim,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_param_transform_spectral_norm(
            IntPtr uVec,
            byte powerIterations,
            float eps,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_param_transform_semi_structured_2to4(
            IntPtr mask2To4,
            byte innerAxis,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_param_transform_scale_shift(
            IntPtr scale,
            IntPtr shift,
            sbyte axis,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_param_transform_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_param_transform_apply(
            IntPtr handle,
            IntPtr weight,
            IntPtr* outTensor
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_new(
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_weight_key_mapper_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_add_exact(
            IntPtr handle,
            byte* hfKeyCstr,
            byte* synopKeyCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_add_prefix(
            IntPtr handle,
            byte* hfPrefixCstr,
            byte* synopPrefixCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_rule_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_map_hf_to_synop(
            IntPtr handle,
            byte* hfKeyCstr,
            byte* outBuf,
            nuint cap,
            nuint* outLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_weight_key_mapper_map_synop_to_hf(
            IntPtr handle,
            byte* synopKeyCstr,
            byte* outBuf,
            nuint cap,
            nuint* outLen,
            byte* outFound
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_sharded_manifest_new(
            byte* formatFamilyCstr,
            byte** shardPaths,
            ulong* shardByteSizes,
            byte* shardDigests32,
            nuint shardCount,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_sharded_manifest_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_sharded_manifest_shard_count(
            IntPtr handle,
            uint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_sharded_manifest_fingerprint(
            IntPtr handle,
            ulong* outFingerprint
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_graph_builder_new(
            byte* modelIdCstr,
            uint hiddenSize,
            IntPtr* outHandle
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void synop_model_graph_builder_free(IntPtr handle);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_graph_builder_add_linear_subnet(
            IntPtr handle,
            byte* roleCstr,
            uint inFeatures,
            uint outFeatures,
            ulong seed
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_graph_builder_connect_ports(
            IntPtr handle,
            byte* srcRoleCstr,
            byte* srcPortCstr,
            byte* dstRoleCstr,
            byte* dstPortCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_graph_builder_pin_fp32_coord_path(
            IntPtr handle,
            byte* canonicalPathCstr
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_graph_builder_build_summary(
            IntPtr handle,
            SynopModelTopologyInfoNative* outTopology
        );

        // ============================================================================
        // 8. JSON Parser, Builtin Recipe Specs & Full 138-Symbol Catalog (6 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_parse_json_kind(
            byte* jsonCstr,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_builtin_recipe_count(nuint* outCount);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_builtin_recipe_family_at(
            nuint index,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_builtin_recipe_model_type_count(
            nuint recipeIndex,
            nuint* outCount
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_builtin_recipe_model_type_at(
            nuint recipeIndex,
            nuint typeIndex,
            byte* outBuf,
            nuint cap,
            nuint* outLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern uint synop_model_architecture_catalog(
            SynopModelArchitectureCatalogNative* outCatalog
        );
    }
}
