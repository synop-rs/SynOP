using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Model
{
    // ============================================================================
    // Managed Value Structs Mirroring Layer 4 `synop-model` PODs (12 PODs + RecipeSpec)
    // ============================================================================

    /// <summary>Managed snapshot of `SynopModelHfConfigInfo` (112B C99 POD).</summary>
    public readonly struct ModelHfConfigInfo
    {
        public readonly double RopeTheta;
        public readonly double RmsNormEps;
        public readonly uint VocabSize;
        public readonly uint HiddenSize;
        public readonly uint IntermediateSize;
        public readonly uint NumHiddenLayers;
        public readonly uint NumAttentionHeads;
        public readonly uint NumKeyValueHeads;
        public readonly uint ArchitecturesCount;
        public readonly string ModelType;

        internal unsafe ModelHfConfigInfo(SynopModelHfConfigInfoNative* raw)
        {
            RopeTheta = raw->RopeTheta;
            RmsNormEps = raw->RmsNormEps;
            VocabSize = raw->VocabSize;
            HiddenSize = raw->HiddenSize;
            IntermediateSize = raw->IntermediateSize;
            NumHiddenLayers = raw->NumHiddenLayers;
            NumAttentionHeads = raw->NumAttentionHeads;
            NumKeyValueHeads = raw->NumKeyValueHeads;
            ArchitecturesCount = raw->ArchitecturesCount;
            ModelType = NativeMethodsFoundation.DecodeFixedUtf8(raw->ModelType, 64);
        }
    }

    /// <summary>Managed snapshot of `SynopModelCardInfo` (208B C99 POD).</summary>
    public readonly struct ModelCardInfo
    {
        public readonly ulong ParameterCountTotal;
        public readonly ulong ParameterCountTiedUnique;
        public readonly ulong TopologyFingerprint;
        public readonly ulong CapabilitiesBits;
        public readonly uint VocabSize;
        public readonly uint MaxContextLen;
        public readonly uint RuntimeSlotCount;
        public readonly string ModelId;
        public readonly string ArchFamily;

        internal unsafe ModelCardInfo(SynopModelCardInfoNative* raw)
        {
            ParameterCountTotal = raw->ParameterCountTotal;
            ParameterCountTiedUnique = raw->ParameterCountTiedUnique;
            TopologyFingerprint = raw->TopologyFingerprint;
            CapabilitiesBits = raw->CapabilitiesBits;
            VocabSize = raw->VocabSize;
            MaxContextLen = raw->MaxContextLen;
            RuntimeSlotCount = raw->RuntimeSlotCount;
            ModelId = NativeMethodsFoundation.DecodeFixedUtf8(raw->ModelId, 96);
            ArchFamily = NativeMethodsFoundation.DecodeFixedUtf8(raw->ArchFamily, 64);
        }
    }

    /// <summary>Managed snapshot of `SynopModelTopologyInfo` (120B C99 POD).</summary>
    public readonly struct ModelTopologyInfo
    {
        public readonly ulong RoleCapabilitiesBits;
        public readonly uint SubnetCount;
        public readonly uint ParamCount;
        public readonly uint EdgeCount;
        public readonly uint PortBindingCount;
        public readonly string ModelId;

        internal unsafe ModelTopologyInfo(SynopModelTopologyInfoNative* raw)
        {
            RoleCapabilitiesBits = raw->RoleCapabilitiesBits;
            SubnetCount = raw->SubnetCount;
            ParamCount = raw->ParamCount;
            EdgeCount = raw->EdgeCount;
            PortBindingCount = raw->PortBindingCount;
            ModelId = NativeMethodsFoundation.DecodeFixedUtf8(raw->ModelId, 96);
        }
    }

    /// <summary>Managed snapshot of `SynopModelPrecisionScopeInfo` (152B C99 POD).</summary>
    public readonly struct ModelPrecisionScopeInfo
    {
        public readonly string ForwardDType;
        public readonly string BackwardDType;
        public readonly string AccumDType;
        public readonly string NormAccumDType;
        public readonly string SoftmaxAccumDType;
        public readonly string ResidualDType;
        public readonly bool AllowTf32;
        public readonly bool AllowFp8Gemm;

        internal unsafe ModelPrecisionScopeInfo(SynopModelPrecisionScopeInfoNative* raw)
        {
            ForwardDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->ForwardDType, 24);
            BackwardDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->BackwardDType, 24);
            AccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->AccumDType, 24);
            NormAccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->NormAccumDType, 24);
            SoftmaxAccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->SoftmaxAccumDType, 24);
            ResidualDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->ResidualDType, 24);
            AllowTf32 = raw->AllowTf32 != 0;
            AllowFp8Gemm = raw->AllowFp8Gemm != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopModelPrecisionPathInfo` (104B C99 POD).</summary>
    public readonly struct ModelPrecisionPathInfo
    {
        public readonly string WeightFormat;
        public readonly string ForwardDType;
        public readonly string AccumDType;
        public readonly bool Fp32CoordPinned;

        internal unsafe ModelPrecisionPathInfo(SynopModelPrecisionPathInfoNative* raw)
        {
            WeightFormat = NativeMethodsFoundation.DecodeFixedUtf8(raw->WeightFormat, 48);
            ForwardDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->ForwardDType, 24);
            AccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->AccumDType, 24);
            Fp32CoordPinned = raw->Fp32CoordPinned != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopModelQatStePolicyInfo` (8B C99 POD).</summary>
    public readonly struct ModelQatStePolicyInfo
    {
        public readonly uint SurrogateKind;
        public readonly byte Mode;
        public readonly bool IsDualAxis;
        public readonly bool StochasticBwdRounding;
        public readonly bool ClampGradOutsideRange;

        internal ModelQatStePolicyInfo(SynopModelQatStePolicyInfoNative raw)
        {
            SurrogateKind = raw.SurrogateKind;
            Mode = raw.Mode;
            IsDualAxis = raw.IsDualAxis != 0;
            StochasticBwdRounding = raw.StochasticBwdRounding != 0;
            ClampGradOutsideRange = raw.ClampGradOutsideRange != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopModelKvCachePrecisionInfo` (84B C99 POD).</summary>
    public readonly struct ModelKvCachePrecisionInfo
    {
        public readonly string KDType;
        public readonly string VDType;
        public readonly string ScaleDType;
        public readonly uint QuantGroupSize;
        public readonly byte DescaleGranularity;
        public readonly byte KScaling;
        public readonly byte VScaling;
        public readonly bool AllowFp8QkGemm;
        public readonly bool ForceFp32SoftmaxLse;
        public readonly bool IsValid;

        internal unsafe ModelKvCachePrecisionInfo(SynopModelKvCachePrecisionInfoNative* raw)
        {
            KDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->KDType, 24);
            VDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->VDType, 24);
            ScaleDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->ScaleDType, 24);
            QuantGroupSize = raw->QuantGroupSize;
            DescaleGranularity = raw->DescaleGranularity;
            KScaling = raw->KScaling;
            VScaling = raw->VScaling;
            AllowFp8QkGemm = raw->AllowFp8QkGemm != 0;
            ForceFp32SoftmaxLse = raw->ForceFp32SoftmaxLse != 0;
            IsValid = raw->IsValid != 0;
        }
    }

    /// <summary>Managed snapshot of `SynopModelModalitySpanHeaderInfo` (112B C99 POD).</summary>
    public readonly struct ModelModalitySpanHeaderInfo
    {
        public readonly byte[] MmHash;
        public readonly uint TokenOffset;
        public readonly uint TokenLen;
        public readonly uint CustomModalityId;
        public readonly byte Flags;
        public readonly string EncoderRole;
        public readonly string Kind;

        internal unsafe ModelModalitySpanHeaderInfo(SynopModelModalitySpanHeaderInfoNative* raw)
        {
            byte[] hash = new byte[32];
            for (int i = 0; i < 32; i++)
            {
                hash[i] = raw->MmHash[i];
            }
            MmHash = hash;
            TokenOffset = raw->TokenOffset;
            TokenLen = raw->TokenLen;
            CustomModalityId = raw->CustomModalityId;
            Flags = raw->Flags;
            EncoderRole = NativeMethodsFoundation.DecodeFixedUtf8(raw->EncoderRole, 32);
            Kind = NativeMethodsFoundation.DecodeFixedUtf8(raw->Kind, 32);
        }
    }

    /// <summary>Managed snapshot of `SynopModelEncoderProjectorBridgeInfo` (144B C99 POD).</summary>
    public readonly struct ModelEncoderProjectorBridgeInfo
    {
        public readonly uint OutputDim;
        public readonly uint CustomModalityId;
        public readonly bool HasProjectorRole;
        public readonly bool RequiresFp32Coords;
        public readonly string Kind;
        public readonly string EncoderRole;
        public readonly string ProjectorRole;
        public readonly string TargetRole;

        internal unsafe ModelEncoderProjectorBridgeInfo(SynopModelEncoderProjectorBridgeInfoNative* raw)
        {
            OutputDim = raw->OutputDim;
            CustomModalityId = raw->CustomModalityId;
            HasProjectorRole = raw->HasProjectorRole != 0;
            RequiresFp32Coords = raw->RequiresFp32Coords != 0;
            Kind = NativeMethodsFoundation.DecodeFixedUtf8(raw->Kind, 32);
            EncoderRole = NativeMethodsFoundation.DecodeFixedUtf8(raw->EncoderRole, 32);
            ProjectorRole = NativeMethodsFoundation.DecodeFixedUtf8(raw->ProjectorRole, 32);
            TargetRole = NativeMethodsFoundation.DecodeFixedUtf8(raw->TargetRole, 32);
        }
    }

    /// <summary>Managed snapshot of `SynopModelWeightSourceInfo` (64B C99 POD).</summary>
    public readonly struct ModelWeightSourceInfo
    {
        public readonly ulong TotalBytes;
        public readonly uint EntryCount;
        public readonly string FormatFamily;

        internal unsafe ModelWeightSourceInfo(SynopModelWeightSourceInfoNative* raw)
        {
            TotalBytes = raw->TotalBytes;
            EntryCount = raw->EntryCount;
            FormatFamily = NativeMethodsFoundation.DecodeFixedUtf8(raw->FormatFamily, 48);
        }
    }

    /// <summary>Managed snapshot of `SynopModelStateStampInfo` (24B C99 POD).</summary>
    public readonly struct ModelStateStampInfo
    {
        public readonly ulong Epoch;
        public readonly ulong Generation;
        public readonly uint SlotCount;

        internal ModelStateStampInfo(SynopModelStateStampInfoNative raw)
        {
            Epoch = raw.Epoch;
            Generation = raw.Generation;
            SlotCount = raw.SlotCount;
        }
    }

    /// <summary>Managed snapshot of `SynopModelArchitectureCatalog` (48B C99 POD).</summary>
    public readonly struct ModelArchitectureCatalog
    {
        public readonly uint ExportedSymbolCount;
        public readonly uint BuiltinRecipeCount;
        public readonly uint QuantRecipePresetCount;
        public readonly uint WeightSourceFormatCount;
        public readonly uint Gpt2UnicodeVocabSize;
        public readonly uint ModelConfigBytes;
        public readonly uint PathPrecisionEntryBytes;
        public readonly uint StateEpochStampBytes;
        public readonly uint ModalityHashBytes;
        public readonly uint ModalitySpanHeaderBytes;
        public readonly uint WeightShardEntryBytes;

        internal ModelArchitectureCatalog(SynopModelArchitectureCatalogNative raw)
        {
            ExportedSymbolCount = raw.ExportedSymbolCount;
            BuiltinRecipeCount = raw.BuiltinRecipeCount;
            QuantRecipePresetCount = raw.QuantRecipePresetCount;
            WeightSourceFormatCount = raw.WeightSourceFormatCount;
            Gpt2UnicodeVocabSize = raw.Gpt2UnicodeVocabSize;
            ModelConfigBytes = raw.ModelConfigBytes;
            PathPrecisionEntryBytes = raw.PathPrecisionEntryBytes;
            StateEpochStampBytes = raw.StateEpochStampBytes;
            ModalityHashBytes = raw.ModalityHashBytes;
            ModalitySpanHeaderBytes = raw.ModalitySpanHeaderBytes;
            WeightShardEntryBytes = raw.WeightShardEntryBytes;
        }
    }

    /// <summary>Builtin architecture recipe family and its supported HuggingFace `model_type` strings.</summary>
    public readonly struct RecipeSpec
    {
        public readonly string FamilyName;
        public readonly string[] SupportedModelTypes;

        public RecipeSpec(string familyName, string[] supportedModelTypes)
        {
            FamilyName = familyName;
            SupportedModelTypes = supportedModelTypes;
        }
    }

    // ============================================================================
    // Internal IL2CPP-Safe String & String-Array Marshaling Helpers
    // ============================================================================

    /// <summary>
    /// Pins a managed sequence of strings as a C99 `const char* const*` array using
    /// `GCHandle.Alloc(..., GCHandleType.Pinned)` for 100% Unity IL2CPP AOT safety.
    /// Always call <see cref="Free"/> inside a `finally` block.
    /// </summary>
    internal struct PinnedUtf8StringArray
    {
        private GCHandle[]? _stringHandles;
        private GCHandle _ptrArrayHandle;

        public unsafe byte** Pointer =>
            _ptrArrayHandle.IsAllocated ? (byte**)_ptrArrayHandle.AddrOfPinnedObject() : null;

        public static bool TryPin(ReadOnlySpan<string> items, out PinnedUtf8StringArray pinned)
        {
            pinned = default;
            int count = items.Length;
            if (count == 0)
            {
                return true;
            }

            GCHandle[] handles = new GCHandle[count];
            IntPtr[] ptrs = new IntPtr[count];
            try
            {
                for (int i = 0; i < count; i++)
                {
                    string s = items[i];
                    if (s == null)
                    {
                        for (int j = 0; j < i; j++)
                        {
                            if (handles[j].IsAllocated)
                            {
                                handles[j].Free();
                            }
                        }
                        return false;
                    }

                    int byteCount = Encoding.UTF8.GetByteCount(s);
                    byte[] utf8 = new byte[byteCount + 1];
                    if (byteCount > 0)
                    {
                        Encoding.UTF8.GetBytes(s, 0, s.Length, utf8, 0);
                    }
                    utf8[byteCount] = 0;
                    handles[i] = GCHandle.Alloc(utf8, GCHandleType.Pinned);
                    ptrs[i] = handles[i].AddrOfPinnedObject();
                }

                GCHandle ptrHandle = GCHandle.Alloc(ptrs, GCHandleType.Pinned);
                pinned._stringHandles = handles;
                pinned._ptrArrayHandle = ptrHandle;
                return true;
            }
            catch
            {
                for (int j = 0; j < count; j++)
                {
                    if (handles[j].IsAllocated)
                    {
                        handles[j].Free();
                    }
                }
                throw;
            }
        }

        public void Free()
        {
            if (_ptrArrayHandle.IsAllocated)
            {
                _ptrArrayHandle.Free();
            }

            if (_stringHandles != null)
            {
                for (int i = 0; i < _stringHandles.Length; i++)
                {
                    if (_stringHandles[i].IsAllocated)
                    {
                        _stringHandles[i].Free();
                    }
                }
                _stringHandles = null;
            }
        }
    }

    internal static unsafe class ModelFfiHelpers
    {
        internal delegate uint QueryCstrDelegate(byte* outBuf, nuint cap, nuint* outLen);
        internal delegate uint QueryOptionalCstrDelegate(byte* outBuf, nuint cap, nuint* outLen, byte* outFound);

        internal static SynopResult<string> QueryCstr(QueryCstrDelegate fn)
        {
            nuint len = 0;
            uint st = fn(null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }

            int byteLen = checked((int)len);
            Span<byte> buf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                st = fn(pBuf, (nuint)buf.Length, &len);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }

                int actualLen = checked((int)len);
                string result = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pBuf, actualLen);
                return SynopResult<string>.Ok(result);
            }
        }

        internal static SynopResult<string?> QueryOptionalCstr(QueryOptionalCstrDelegate fn)
        {
            nuint len = 0;
            byte found = 0;
            uint st = fn(null, 0, &len, &found);
            if (st != 0u)
            {
                return SynopResult<string?>.FromLastError(st);
            }

            if (found == 0)
            {
                return SynopResult<string?>.Ok(null);
            }

            int byteLen = checked((int)len);
            Span<byte> buf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                st = fn(pBuf, (nuint)buf.Length, &len, &found);
                if (st != 0u)
                {
                    return SynopResult<string?>.FromLastError(st);
                }

                if (found == 0)
                {
                    return SynopResult<string?>.Ok(null);
                }

                int actualLen = checked((int)len);
                string result = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pBuf, actualLen);
                return SynopResult<string?>.Ok(result);
            }
        }
    }

    // ============================================================================
    // 1. HfConfig, WeightBank, AdapterLayerWeights, AdapterBank, BoundModelRuntime
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelHfConfigHandle`.</summary>
    public sealed class HfConfig : IDisposable
    {
        private IntPtr _handle;

        internal HfConfig(IntPtr rawHandle)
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

        ~HfConfig()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_hf_config_free(h);
            }
        }

        public static unsafe SynopResult<HfConfig> FromJson(string json)
        {
            if (json == null)
            {
                return SynopResult<HfConfig>.Err(SynopStatus.ErrNullPointer, "json is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(json);
            Span<byte> jsonBuf = byteCount < 512 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(json, jsonBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pJson = jsonBuf)
            {
                uint st = NativeMethodsModel.synop_model_hf_config_from_json(pJson, &raw);
                return st == 0u
                    ? SynopResult<HfConfig>.Ok(new HfConfig(raw))
                    : SynopResult<HfConfig>.FromLastError(st);
            }
        }

        public unsafe SynopResult<ModelHfConfigInfo> Info()
        {
            SynopModelHfConfigInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_hf_config_info(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelHfConfigInfo>.Ok(new ModelHfConfigInfo(&raw))
                : SynopResult<ModelHfConfigInfo>.FromLastError(st);
        }

        public unsafe SynopResult<string> ArchitectureAt(nuint index)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_hf_config_architecture_at(_handle, index, buf, cap, len));
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelWeightBankHandle`.</summary>
    public sealed class WeightBank : IDisposable
    {
        private IntPtr _handle;

        internal WeightBank(IntPtr rawHandle)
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

        ~WeightBank()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_weight_bank_free(h);
            }
        }

        public unsafe SynopResult<ulong> Epoch()
        {
            ulong epoch = 0;
            uint st = NativeMethodsModel.synop_model_weight_bank_epoch(_handle, &epoch);
            return st == 0u
                ? SynopResult<ulong>.Ok(epoch)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> TotalPhysicalBytes()
        {
            ulong bytes = 0;
            uint st = NativeMethodsModel.synop_model_weight_bank_total_physical_bytes(_handle, &bytes);
            return st == 0u
                ? SynopResult<ulong>.Ok(bytes)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<bool> VerifyComplete()
        {
            byte ok = 0;
            uint st = NativeMethodsModel.synop_model_weight_bank_verify_complete(_handle, &ok);
            return st == 0u
                ? SynopResult<bool>.Ok(ok != 0)
                : SynopResult<bool>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelAdapterLayerWeightsHandle`.</summary>
    public sealed class AdapterLayerWeights : IDisposable
    {
        private IntPtr _handle;

        internal AdapterLayerWeights(IntPtr rawHandle)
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

        ~AdapterLayerWeights()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_adapter_layer_free(h);
            }
        }

        public static unsafe SynopResult<AdapterLayerWeights> LoRA(
            uint pathIndex,
            Tensor loraA,
            Tensor loraB,
            ushort rank,
            float alpha = 16.0f)
        {
            if (loraA == null)
            {
                return SynopResult<AdapterLayerWeights>.Err(SynopStatus.ErrNullPointer, "loraA is null");
            }
            if (loraB == null)
            {
                return SynopResult<AdapterLayerWeights>.Err(SynopStatus.ErrNullPointer, "loraB is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_adapter_layer_lora(
                pathIndex,
                loraA.RawHandle,
                loraB.RawHandle,
                rank,
                alpha,
                &raw
            );
            return st == 0u
                ? SynopResult<AdapterLayerWeights>.Ok(new AdapterLayerWeights(raw))
                : SynopResult<AdapterLayerWeights>.FromLastError(st);
        }

        public static unsafe SynopResult<AdapterLayerWeights> Steering(
            uint pathIndex,
            Tensor vector,
            float alpha = 1.0f)
        {
            if (vector == null)
            {
                return SynopResult<AdapterLayerWeights>.Err(SynopStatus.ErrNullPointer, "vector is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_adapter_layer_steering(
                pathIndex,
                vector.RawHandle,
                alpha,
                &raw
            );
            return st == 0u
                ? SynopResult<AdapterLayerWeights>.Ok(new AdapterLayerWeights(raw))
                : SynopResult<AdapterLayerWeights>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Apply(Tensor baseWeight)
        {
            if (baseWeight == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "baseWeight is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_adapter_layer_apply(_handle, baseWeight.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelAdapterBankHandle`.</summary>
    public sealed class AdapterBank : IDisposable
    {
        private IntPtr _handle;

        internal AdapterBank(IntPtr rawHandle)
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

        ~AdapterBank()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_adapter_bank_free(h);
            }
        }

        public unsafe SynopResult<uint> AdapterCount()
        {
            uint count = 0;
            uint st = NativeMethodsModel.synop_model_adapter_bank_adapter_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> RegisterAdapter(
            uint adapterId,
            string name,
            string role,
            ReadOnlySpan<AdapterLayerWeights> layers,
            string? kind = "lora")
        {
            if (name == null)
            {
                return SynopResult<ulong>.Err(SynopStatus.ErrNullPointer, "name is null");
            }
            if (role == null)
            {
                return SynopResult<ulong>.Err(SynopStatus.ErrNullPointer, "role is null");
            }

            int nameLen = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = nameLen < 256 ? stackalloc byte[nameLen + 1] : new byte[nameLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            int kindLen = (kind != null && kind.Length > 0) ? Encoding.UTF8.GetByteCount(kind) : 0;
            Span<byte> kindBuf = kindLen > 0
                ? (kindLen < 256 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1])
                : Span<byte>.Empty;
            if (kind != null && kind.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);
            }

            int layerCount = layers.Length;
            Span<IntPtr> rawLayers = layerCount <= 64 ? stackalloc IntPtr[layerCount] : new IntPtr[layerCount];
            for (int i = 0; i < layerCount; i++)
            {
                rawLayers[i] = layers[i] != null ? layers[i].RawHandle : IntPtr.Zero;
            }

            ulong epoch = 0;
            fixed (byte* pName = nameBuf)
            fixed (byte* pRole = roleBuf)
            fixed (byte* pKind = kindBuf)
            fixed (IntPtr* pLayers = rawLayers)
            {
                uint st = NativeMethodsModel.synop_model_adapter_bank_register_adapter(
                    _handle,
                    adapterId,
                    pName,
                    pRole,
                    kindLen > 0 ? pKind : null,
                    layerCount > 0 ? pLayers : null,
                    (nuint)layerCount,
                    &epoch
                );
                return st == 0u
                    ? SynopResult<ulong>.Ok(epoch)
                    : SynopResult<ulong>.FromLastError(st);
            }
        }

        public unsafe SynopResult<ulong> SwapActiveAdapter(uint? adapterId)
        {
            ulong epoch = 0;
            uint st = NativeMethodsModel.synop_model_adapter_bank_swap_active_adapter(
                _handle,
                adapterId.HasValue,
                adapterId.GetValueOrDefault(0u),
                &epoch
            );
            return st == 0u
                ? SynopResult<ulong>.Ok(epoch)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> UnloadAdapter(uint adapterId)
        {
            ulong epoch = 0;
            uint st = NativeMethodsModel.synop_model_adapter_bank_unload_adapter(_handle, adapterId, &epoch);
            return st == 0u
                ? SynopResult<ulong>.Ok(epoch)
                : SynopResult<ulong>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelBoundRuntimeHandle`.</summary>
    public sealed class BoundModelRuntime : IDisposable
    {
        private IntPtr _handle;

        internal BoundModelRuntime(IntPtr rawHandle)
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

        ~BoundModelRuntime()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_bound_runtime_free(h);
            }
        }

        public unsafe SynopResult<string> ModelId()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_bound_runtime_model_id(_handle, buf, cap, len));
        }

        public unsafe SynopResult<uint> AdapterCount()
        {
            uint count = 0;
            uint st = NativeMethodsModel.synop_model_bound_runtime_adapter_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }
    }

    // ============================================================================
    // 2. PrecisionMapManager & ModelStateContainer
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelPrecisionManagerHandle`.</summary>
    public sealed class PrecisionMapManager : IDisposable
    {
        private IntPtr _handle;

        internal PrecisionMapManager(IntPtr rawHandle)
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

        ~PrecisionMapManager()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_precision_manager_free(h);
            }
        }

        public unsafe SynopResult<ulong> GuardEpoch()
        {
            ulong epoch = 0;
            uint st = NativeMethodsModel.synop_model_precision_manager_guard_epoch(_handle, &epoch);
            return st == 0u
                ? SynopResult<ulong>.Ok(epoch)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ModelPrecisionPathInfo> ResolvePath(uint pathIndex, string? role = "backbone")
        {
            int roleLen = (role != null && role.Length > 0) ? Encoding.UTF8.GetByteCount(role) : 0;
            Span<byte> roleBuf = roleLen > 0
                ? (roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1])
                : Span<byte>.Empty;
            if (role != null && role.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);
            }

            SynopModelPrecisionPathInfoNative raw = default;
            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_precision_manager_resolve_path(
                    _handle,
                    pathIndex,
                    roleLen > 0 ? pRole : null,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelPrecisionPathInfo>.Ok(new ModelPrecisionPathInfo(&raw))
                    : SynopResult<ModelPrecisionPathInfo>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelStateContainerHandle`.</summary>
    public sealed class ModelStateContainer : IDisposable
    {
        private IntPtr _handle;

        internal ModelStateContainer(IntPtr rawHandle)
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

        ~ModelStateContainer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_state_container_free(h);
            }
        }

        public unsafe SynopResult<ModelStateStampInfo> Stamp()
        {
            SynopModelStateStampInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_state_container_stamp(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelStateStampInfo>.Ok(new ModelStateStampInfo(raw))
                : SynopResult<ModelStateStampInfo>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> AdvanceEpoch(ulong expectedEpoch)
        {
            ulong next = 0;
            uint st = NativeMethodsModel.synop_model_state_container_advance_epoch(_handle, expectedEpoch, &next);
            return st == 0u
                ? SynopResult<ulong>.Ok(next)
                : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopUnitResult InsertSpiking(string role, uint slotId, Tensor membranePotential)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }
            if (membranePotential == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "membranePotential is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_spiking(
                    _handle,
                    pRole,
                    slotId,
                    membranePotential.RawHandle
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult InsertWorldLatent(
            string role,
            uint slotId,
            Tensor latentZ,
            ulong worldStep = 0UL)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }
            if (latentZ == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "latentZ is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_world_latent(
                    _handle,
                    pRole,
                    slotId,
                    latentZ.RawHandle,
                    worldStep
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult InsertControlWindow(
            string role,
            uint slotId,
            Tensor obsWindow,
            Tensor actionChunk,
            uint controlHz = 50u,
            ulong tick = 0UL)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }
            if (obsWindow == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "obsWindow is null"));
            }
            if (actionChunk == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "actionChunk is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_control_window(
                    _handle,
                    pRole,
                    slotId,
                    obsWindow.RawHandle,
                    actionChunk.RawHandle,
                    controlHz,
                    tick
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult InsertDenoisingTrajectory(
            string role,
            uint slotId,
            Tensor noisyLatent,
            uint totalSteps = 10u)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }
            if (noisyLatent == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "noisyLatent is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_denoising_trajectory(
                    _handle,
                    pRole,
                    slotId,
                    noisyLatent.RawHandle,
                    totalSteps
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> InsertDiscreteDiffusion(
            string role,
            uint slotId,
            ReadOnlySpan<uint> promptTokens,
            nuint genLen = 8,
            uint maskTokenId = 0u,
            uint totalSteps = 4u)
        {
            if (role == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "role is null");
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            uint remaining = 0;
            fixed (byte* pRole = roleBuf)
            fixed (uint* pPrompt = promptTokens)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_discrete_diffusion(
                    _handle,
                    pRole,
                    slotId,
                    promptTokens.IsEmpty ? null : pPrompt,
                    (nuint)promptTokens.Length,
                    genLen,
                    maskTokenId,
                    totalSteps,
                    &remaining
                );
                return st == 0u
                    ? SynopResult<uint>.Ok(remaining)
                    : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult InsertCalibrationStats(string role, uint slotId, Tensor amaxTensor)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }
            if (amaxTensor == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "amaxTensor is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_state_container_insert_calibration_stats(
                    _handle,
                    pRole,
                    slotId,
                    amaxTensor.RawHandle
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<ModelStateContainer> ForkBranch(bool deep = false)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_state_container_fork_branch(_handle, deep, &raw);
            return st == 0u
                ? SynopResult<ModelStateContainer>.Ok(new ModelStateContainer(raw))
                : SynopResult<ModelStateContainer>.FromLastError(st);
        }
    }

    // ============================================================================
    // 3. BuiltArchitecture & ArchitectureRegistry
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelBuiltArchHandle`.</summary>
    public sealed class BuiltArchitecture : IDisposable
    {
        private IntPtr _handle;

        internal BuiltArchitecture(IntPtr rawHandle)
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

        ~BuiltArchitecture()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_built_arch_free(h);
            }
        }

        public unsafe SynopResult<string> FamilyName()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_built_arch_family_name(_handle, buf, cap, len));
        }

        public unsafe SynopResult<string> ModelType()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_built_arch_model_type(_handle, buf, cap, len));
        }

        public unsafe SynopResult<ModelCardInfo> Card()
        {
            SynopModelCardInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_built_arch_card(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelCardInfo>.Ok(new ModelCardInfo(&raw))
                : SynopResult<ModelCardInfo>.FromLastError(st);
        }

        public unsafe SynopResult<ModelTopologyInfo> Topology()
        {
            SynopModelTopologyInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_built_arch_topology(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelTopologyInfo>.Ok(new ModelTopologyInfo(&raw))
                : SynopResult<ModelTopologyInfo>.FromLastError(st);
        }

        public unsafe SynopResult<string> ParamPathAt(nuint index)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_built_arch_param_path_at(_handle, index, buf, cap, len));
        }

        public unsafe SynopResult<string> CanonicalParamPathAt(nuint index)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_built_arch_canonical_param_path_at(_handle, index, buf, cap, len));
        }

        public unsafe SynopResult<string?> MapHfKey(string hfKey)
        {
            if (hfKey == null)
            {
                return SynopResult<string?>.Err(SynopStatus.ErrNullPointer, "hfKey is null");
            }

            int keyLen = Encoding.UTF8.GetByteCount(hfKey);
            Span<byte> keyBuf = keyLen < 256 ? stackalloc byte[keyLen + 1] : new byte[keyLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(hfKey, keyBuf);

            fixed (byte* pKey = keyBuf)
            {
                nuint len = 0;
                byte found = 0;
                uint st = NativeMethodsModel.synop_model_built_arch_map_hf_key(
                    _handle, pKey, null, 0, &len, &found);
                if (st != 0u)
                {
                    return SynopResult<string?>.FromLastError(st);
                }
                if (found == 0)
                {
                    return SynopResult<string?>.Ok(null);
                }

                int byteLen = checked((int)len);
                Span<byte> outBuf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsModel.synop_model_built_arch_map_hf_key(
                        _handle, pKey, pOut, (nuint)outBuf.Length, &len, &found);
                    if (st != 0u)
                    {
                        return SynopResult<string?>.FromLastError(st);
                    }
                    if (found == 0)
                    {
                        return SynopResult<string?>.Ok(null);
                    }

                    int actualLen = checked((int)len);
                    string mapped = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pOut, actualLen);
                    return SynopResult<string?>.Ok(mapped);
                }
            }
        }

        public unsafe SynopResult<Tensor> Forward(Tensor input, string? entryRole = "backbone")
        {
            if (input == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "input is null");
            }

            int roleLen = (entryRole != null && entryRole.Length > 0) ? Encoding.UTF8.GetByteCount(entryRole) : 0;
            Span<byte> roleBuf = roleLen > 0
                ? (roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1])
                : Span<byte>.Empty;
            if (entryRole != null && entryRole.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(entryRole, roleBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_built_arch_forward(
                    _handle,
                    input.RawHandle,
                    roleLen > 0 ? pRole : null,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }

        public unsafe SynopResult<PrecisionMapManager> PrecisionManager(string? preset = "mixed_bf16")
        {
            int presetLen = (preset != null && preset.Length > 0) ? Encoding.UTF8.GetByteCount(preset) : 0;
            Span<byte> presetBuf = presetLen > 0
                ? (presetLen < 256 ? stackalloc byte[presetLen + 1] : new byte[presetLen + 1])
                : Span<byte>.Empty;
            if (preset != null && preset.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(preset, presetBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pPreset = presetBuf)
            {
                uint st = NativeMethodsModel.synop_model_built_arch_precision_manager(
                    _handle,
                    presetLen > 0 ? pPreset : null,
                    &raw
                );
                return st == 0u
                    ? SynopResult<PrecisionMapManager>.Ok(new PrecisionMapManager(raw))
                    : SynopResult<PrecisionMapManager>.FromLastError(st);
            }
        }

        public unsafe SynopResult<WeightBank> CreateWeightBank()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_built_arch_create_weight_bank(_handle, &raw);
            return st == 0u
                ? SynopResult<WeightBank>.Ok(new WeightBank(raw))
                : SynopResult<WeightBank>.FromLastError(st);
        }

        public unsafe SynopResult<AdapterBank> CreateAdapterBank(WeightBank weightBank, uint maxResident = 64u)
        {
            if (weightBank == null)
            {
                return SynopResult<AdapterBank>.Err(SynopStatus.ErrNullPointer, "weightBank is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_built_arch_create_adapter_bank(
                _handle,
                weightBank.RawHandle,
                maxResident,
                &raw
            );
            return st == 0u
                ? SynopResult<AdapterBank>.Ok(new AdapterBank(raw))
                : SynopResult<AdapterBank>.FromLastError(st);
        }

        public unsafe SynopResult<BoundModelRuntime> CreateBoundRuntime(AdapterBank adapterBank)
        {
            if (adapterBank == null)
            {
                return SynopResult<BoundModelRuntime>.Err(SynopStatus.ErrNullPointer, "adapterBank is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_built_arch_create_bound_runtime(
                _handle,
                adapterBank.RawHandle,
                &raw
            );
            return st == 0u
                ? SynopResult<BoundModelRuntime>.Ok(new BoundModelRuntime(raw))
                : SynopResult<BoundModelRuntime>.FromLastError(st);
        }

        public unsafe SynopResult<ModelStateContainer> StateContainer()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_built_arch_state_container(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelStateContainer>.Ok(new ModelStateContainer(raw))
                : SynopResult<ModelStateContainer>.FromLastError(st);
        }

        public unsafe SynopResult<ModelWeightSourceInfo> InspectWeightSource(
            string format,
            ReadOnlySpan<byte> rawBytes)
        {
            if (format == null)
            {
                return SynopResult<ModelWeightSourceInfo>.Err(SynopStatus.ErrNullPointer, "format is null");
            }

            int fmtLen = Encoding.UTF8.GetByteCount(format);
            Span<byte> fmtBuf = fmtLen < 256 ? stackalloc byte[fmtLen + 1] : new byte[fmtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(format, fmtBuf);

            SynopModelWeightSourceInfoNative raw = default;
            fixed (byte* pFmt = fmtBuf)
            fixed (byte* pRaw = rawBytes)
            {
                uint st = NativeMethodsModel.synop_model_built_arch_inspect_weight_source(
                    _handle,
                    pFmt,
                    rawBytes.IsEmpty ? null : pRaw,
                    (nuint)rawBytes.Length,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelWeightSourceInfo>.Ok(new ModelWeightSourceInfo(&raw))
                    : SynopResult<ModelWeightSourceInfo>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelArchRegistryHandle`.</summary>
    public sealed class ArchitectureRegistry : IDisposable
    {
        private IntPtr _handle;

        internal ArchitectureRegistry(IntPtr rawHandle)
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

        ~ArchitectureRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_arch_registry_free(h);
            }
        }

        public static unsafe SynopResult<ArchitectureRegistry> WithBuiltins()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_arch_registry_with_builtins(&raw);
            return st == 0u
                ? SynopResult<ArchitectureRegistry>.Ok(new ArchitectureRegistry(raw))
                : SynopResult<ArchitectureRegistry>.FromLastError(st);
        }

        public unsafe SynopResult<uint> RecipeCount()
        {
            uint count = 0;
            uint st = NativeMethodsModel.synop_model_arch_registry_recipe_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> SupportsModelType(string modelType)
        {
            if (modelType == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "modelType is null");
            }

            int mtLen = Encoding.UTF8.GetByteCount(modelType);
            Span<byte> mtBuf = mtLen < 256 ? stackalloc byte[mtLen + 1] : new byte[mtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(modelType, mtBuf);

            byte supported = 0;
            fixed (byte* pMt = mtBuf)
            {
                uint st = NativeMethodsModel.synop_model_arch_registry_supports_model_type(
                    _handle, pMt, &supported);
                return st == 0u
                    ? SynopResult<bool>.Ok(supported != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }

        public unsafe SynopResult<BuiltArchitecture> BuildFromJson(string configJson, ulong seed = 42UL)
        {
            if (configJson == null)
            {
                return SynopResult<BuiltArchitecture>.Err(SynopStatus.ErrNullPointer, "configJson is null");
            }

            int jsLen = Encoding.UTF8.GetByteCount(configJson);
            Span<byte> jsBuf = jsLen < 512 ? stackalloc byte[jsLen + 1] : new byte[jsLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(configJson, jsBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pJs = jsBuf)
            {
                uint st = NativeMethodsModel.synop_model_arch_registry_build_from_json(
                    _handle, pJs, seed, &raw);
                return st == 0u
                    ? SynopResult<BuiltArchitecture>.Ok(new BuiltArchitecture(raw))
                    : SynopResult<BuiltArchitecture>.FromLastError(st);
            }
        }

        public unsafe SynopResult<BuiltArchitecture> BuildFromConfig(HfConfig cfg, ulong seed = 42UL)
        {
            if (cfg == null)
            {
                return SynopResult<BuiltArchitecture>.Err(SynopStatus.ErrNullPointer, "cfg is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_arch_registry_build_from_config(
                _handle, cfg.RawHandle, seed, &raw);
            return st == 0u
                ? SynopResult<BuiltArchitecture>.Ok(new BuiltArchitecture(raw))
                : SynopResult<BuiltArchitecture>.FromLastError(st);
        }
    }

    // ============================================================================
    // 4. Pure-Rust Multilingual Tokenizers & Registry
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelTokenizerHandle`.</summary>
    public sealed class Tokenizer : IDisposable
    {
        private IntPtr _handle;

        internal Tokenizer(IntPtr rawHandle)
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

        ~Tokenizer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_tokenizer_free(h);
            }
        }

        public static unsafe SynopResult<Tokenizer> FromHfJson(string json)
        {
            if (json == null)
            {
                return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "json is null");
            }

            int jsLen = Encoding.UTF8.GetByteCount(json);
            Span<byte> jsBuf = jsLen < 512 ? stackalloc byte[jsLen + 1] : new byte[jsLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(json, jsBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pJs = jsBuf)
            {
                uint st = NativeMethodsModel.synop_model_tokenizer_from_hf_json(pJs, &raw);
                return st == 0u
                    ? SynopResult<Tokenizer>.Ok(new Tokenizer(raw))
                    : SynopResult<Tokenizer>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<Tokenizer> ByteLevelBpe(
            ReadOnlySpan<string> vocabTokens,
            ReadOnlySpan<uint> vocabIds,
            ReadOnlySpan<string> mergeLefts = default,
            ReadOnlySpan<string> mergeRights = default,
            ReadOnlySpan<uint> specialIds = default)
        {
            if (vocabTokens.Length != vocabIds.Length)
            {
                return SynopResult<Tokenizer>.Err(
                    SynopStatus.ErrInvalidArg,
                    "vocabTokens and vocabIds must have equal length"
                );
            }
            if (mergeLefts.Length != mergeRights.Length)
            {
                return SynopResult<Tokenizer>.Err(
                    SynopStatus.ErrInvalidArg,
                    "mergeLefts and mergeRights must have equal length"
                );
            }

            PinnedUtf8StringArray pinnedVocab = default;
            PinnedUtf8StringArray pinnedLefts = default;
            PinnedUtf8StringArray pinnedRights = default;
            try
            {
                if (!PinnedUtf8StringArray.TryPin(vocabTokens, out pinnedVocab))
                {
                    return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "vocabTokens contains null");
                }
                if (!PinnedUtf8StringArray.TryPin(mergeLefts, out pinnedLefts))
                {
                    return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "mergeLefts contains null");
                }
                if (!PinnedUtf8StringArray.TryPin(mergeRights, out pinnedRights))
                {
                    return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "mergeRights contains null");
                }

                IntPtr raw = IntPtr.Zero;
                fixed (uint* pVocabIds = vocabIds)
                fixed (uint* pSpecialIds = specialIds)
                {
                    uint st = NativeMethodsModel.synop_model_tokenizer_byte_level_bpe_new(
                        pinnedVocab.Pointer,
                        vocabIds.IsEmpty ? null : pVocabIds,
                        (nuint)vocabTokens.Length,
                        pinnedLefts.Pointer,
                        pinnedRights.Pointer,
                        (nuint)mergeLefts.Length,
                        specialIds.IsEmpty ? null : pSpecialIds,
                        (nuint)specialIds.Length,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<Tokenizer>.Ok(new Tokenizer(raw))
                        : SynopResult<Tokenizer>.FromLastError(st);
                }
            }
            finally
            {
                pinnedRights.Free();
                pinnedLefts.Free();
                pinnedVocab.Free();
            }
        }

        public static unsafe SynopResult<Tokenizer> WordPiece(
            ReadOnlySpan<string> vocabTokens,
            ReadOnlySpan<uint> vocabIds,
            string continuingPrefix = "##",
            ReadOnlySpan<uint> specialIds = default,
            bool lowercase = true)
        {
            if (continuingPrefix == null)
            {
                return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "continuingPrefix is null");
            }
            if (vocabTokens.Length != vocabIds.Length)
            {
                return SynopResult<Tokenizer>.Err(
                    SynopStatus.ErrInvalidArg,
                    "vocabTokens and vocabIds must have equal length"
                );
            }

            int prefLen = Encoding.UTF8.GetByteCount(continuingPrefix);
            Span<byte> prefBuf = prefLen < 256 ? stackalloc byte[prefLen + 1] : new byte[prefLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(continuingPrefix, prefBuf);

            PinnedUtf8StringArray pinnedVocab = default;
            try
            {
                if (!PinnedUtf8StringArray.TryPin(vocabTokens, out pinnedVocab))
                {
                    return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "vocabTokens contains null");
                }

                IntPtr raw = IntPtr.Zero;
                fixed (uint* pVocabIds = vocabIds)
                fixed (byte* pPref = prefBuf)
                fixed (uint* pSpecialIds = specialIds)
                {
                    uint st = NativeMethodsModel.synop_model_tokenizer_wordpiece_new(
                        pinnedVocab.Pointer,
                        vocabIds.IsEmpty ? null : pVocabIds,
                        (nuint)vocabTokens.Length,
                        pPref,
                        specialIds.IsEmpty ? null : pSpecialIds,
                        (nuint)specialIds.Length,
                        lowercase,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<Tokenizer>.Ok(new Tokenizer(raw))
                        : SynopResult<Tokenizer>.FromLastError(st);
                }
            }
            finally
            {
                pinnedVocab.Free();
            }
        }

        public static unsafe SynopResult<Tokenizer> Unigram(
            ReadOnlySpan<string> pieces,
            ReadOnlySpan<double> scores,
            ReadOnlySpan<uint> specialIds = default,
            bool addDummyPrefix = true)
        {
            if (pieces.Length != scores.Length)
            {
                return SynopResult<Tokenizer>.Err(
                    SynopStatus.ErrInvalidArg,
                    "pieces and scores must have equal length"
                );
            }

            PinnedUtf8StringArray pinnedPieces = default;
            try
            {
                if (!PinnedUtf8StringArray.TryPin(pieces, out pinnedPieces))
                {
                    return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "pieces contains null");
                }

                IntPtr raw = IntPtr.Zero;
                fixed (double* pScores = scores)
                fixed (uint* pSpecialIds = specialIds)
                {
                    uint st = NativeMethodsModel.synop_model_tokenizer_unigram_new(
                        pinnedPieces.Pointer,
                        scores.IsEmpty ? null : pScores,
                        (nuint)pieces.Length,
                        specialIds.IsEmpty ? null : pSpecialIds,
                        (nuint)specialIds.Length,
                        addDummyPrefix,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<Tokenizer>.Ok(new Tokenizer(raw))
                        : SynopResult<Tokenizer>.FromLastError(st);
                }
            }
            finally
            {
                pinnedPieces.Free();
            }
        }

        public unsafe SynopResult<string> AlgorithmName()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_tokenizer_algorithm_name(_handle, buf, cap, len));
        }

        public unsafe SynopResult<uint> VocabSize()
        {
            uint size = 0;
            uint st = NativeMethodsModel.synop_model_tokenizer_vocab_size(_handle, &size);
            return st == 0u
                ? SynopResult<uint>.Ok(size)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint?> TokenToId(string token)
        {
            if (token == null)
            {
                return SynopResult<uint?>.Err(SynopStatus.ErrNullPointer, "token is null");
            }

            int tokLen = Encoding.UTF8.GetByteCount(token);
            Span<byte> tokBuf = tokLen < 256 ? stackalloc byte[tokLen + 1] : new byte[tokLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(token, tokBuf);

            uint id = 0;
            byte found = 0;
            fixed (byte* pTok = tokBuf)
            {
                uint st = NativeMethodsModel.synop_model_tokenizer_token_to_id(_handle, pTok, &id, &found);
                if (st != 0u)
                {
                    return SynopResult<uint?>.FromLastError(st);
                }
                return SynopResult<uint?>.Ok(found != 0 ? (uint?)id : null);
            }
        }

        public unsafe SynopResult<string?> IdToToken(uint id)
        {
            return ModelFfiHelpers.QueryOptionalCstr((buf, cap, len, found) =>
                NativeMethodsModel.synop_model_tokenizer_id_to_token(_handle, id, buf, cap, len, found));
        }

        public unsafe SynopResult<bool> IsSpecialToken(uint id)
        {
            byte isSpec = 0;
            uint st = NativeMethodsModel.synop_model_tokenizer_is_special_token(_handle, id, &isSpec);
            return st == 0u
                ? SynopResult<bool>.Ok(isSpec != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<uint[]> Encode(string text, bool addSpecialTokens = true)
        {
            if (text == null)
            {
                return SynopResult<uint[]>.Err(SynopStatus.ErrNullPointer, "text is null");
            }

            int txtLen = Encoding.UTF8.GetByteCount(text);
            Span<byte> txtBuf = txtLen < 512 ? stackalloc byte[txtLen + 1] : new byte[txtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(text, txtBuf);

            fixed (byte* pTxt = txtBuf)
            {
                nuint needed = 0;
                uint st = NativeMethodsModel.synop_model_tokenizer_encode(
                    _handle, pTxt, addSpecialTokens, null, 0, &needed);
                if (st != 0u)
                {
                    return SynopResult<uint[]>.FromLastError(st);
                }

                int count = checked((int)needed);
                if (count == 0)
                {
                    return SynopResult<uint[]>.Ok(Array.Empty<uint>());
                }

                uint[] output = new uint[count];
                fixed (uint* pOut = output)
                {
                    st = NativeMethodsModel.synop_model_tokenizer_encode(
                        _handle, pTxt, addSpecialTokens, pOut, (nuint)count, &needed);
                    if (st != 0u)
                    {
                        return SynopResult<uint[]>.FromLastError(st);
                    }
                }

                int actual = checked((int)needed);
                if (actual != count)
                {
                    Array.Resize(ref output, actual);
                }
                return SynopResult<uint[]>.Ok(output);
            }
        }

        public unsafe SynopResult<string> Decode(ReadOnlySpan<uint> ids, bool skipSpecialTokens = true)
        {
            fixed (uint* pIds = ids)
            {
                nuint len = 0;
                uint st = NativeMethodsModel.synop_model_tokenizer_decode(
                    _handle,
                    ids.IsEmpty ? null : pIds,
                    (nuint)ids.Length,
                    skipSpecialTokens,
                    null,
                    0,
                    &len
                );
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }

                int byteLen = checked((int)len);
                Span<byte> outBuf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsModel.synop_model_tokenizer_decode(
                        _handle,
                        ids.IsEmpty ? null : pIds,
                        (nuint)ids.Length,
                        skipSpecialTokens,
                        pOut,
                        (nuint)outBuf.Length,
                        &len
                    );
                    if (st != 0u)
                    {
                        return SynopResult<string>.FromLastError(st);
                    }

                    int actualLen = checked((int)len);
                    string decoded = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pOut, actualLen);
                    return SynopResult<string>.Ok(decoded);
                }
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelTokenizerRegistryHandle`.</summary>
    public sealed class TokenizerRegistry : IDisposable
    {
        private IntPtr _handle;

        internal TokenizerRegistry(IntPtr rawHandle)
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

        ~TokenizerRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_tokenizer_registry_free(h);
            }
        }

        public static unsafe SynopResult<TokenizerRegistry> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_tokenizer_registry_new(&raw);
            return st == 0u
                ? SynopResult<TokenizerRegistry>.Ok(new TokenizerRegistry(raw))
                : SynopResult<TokenizerRegistry>.FromLastError(st);
        }

        public unsafe SynopResult<Tokenizer> LoadHfJson(string json)
        {
            if (json == null)
            {
                return SynopResult<Tokenizer>.Err(SynopStatus.ErrNullPointer, "json is null");
            }

            int jsLen = Encoding.UTF8.GetByteCount(json);
            Span<byte> jsBuf = jsLen < 512 ? stackalloc byte[jsLen + 1] : new byte[jsLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(json, jsBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pJs = jsBuf)
            {
                uint st = NativeMethodsModel.synop_model_tokenizer_registry_load_hf_json(_handle, pJs, &raw);
                return st == 0u
                    ? SynopResult<Tokenizer>.Ok(new Tokenizer(raw))
                    : SynopResult<Tokenizer>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 5. Modality Safety, Payloads, Codecs, Glob, Transforms, Mapper, Manifest & Builder
    // ============================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelActionSafetyBoundsHandle`.</summary>
    public sealed class ActionSafetyBounds : IDisposable
    {
        private IntPtr _handle;

        internal ActionSafetyBounds(IntPtr rawHandle)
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

        ~ActionSafetyBounds()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_action_safety_bounds_free(h);
            }
        }

        public static unsafe SynopResult<ActionSafetyBounds> Create(
            ReadOnlySpan<float> lower,
            ReadOnlySpan<float> upper,
            float? maxAbsDelta = null)
        {
            if (lower.Length != upper.Length)
            {
                return SynopResult<ActionSafetyBounds>.Err(
                    SynopStatus.ErrInvalidArg,
                    "lower and upper bounds must have equal length"
                );
            }

            IntPtr raw = IntPtr.Zero;
            fixed (float* pLower = lower)
            fixed (float* pUpper = upper)
            {
                uint st = NativeMethodsModel.synop_model_action_safety_bounds_new(
                    lower.IsEmpty ? null : pLower,
                    upper.IsEmpty ? null : pUpper,
                    (nuint)lower.Length,
                    maxAbsDelta.HasValue,
                    maxAbsDelta.GetValueOrDefault(0.0f),
                    &raw
                );
                return st == 0u
                    ? SynopResult<ActionSafetyBounds>.Ok(new ActionSafetyBounds(raw))
                    : SynopResult<ActionSafetyBounds>.FromLastError(st);
            }
        }

        public unsafe SynopResult<Tensor> Clamp(Tensor chunk, ReadOnlySpan<float> prevAction = default)
        {
            if (chunk == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "chunk is null");
            }

            IntPtr raw = IntPtr.Zero;
            fixed (float* pPrev = prevAction)
            {
                uint st = NativeMethodsModel.synop_model_action_safety_bounds_clamp(
                    _handle,
                    chunk.RawHandle,
                    prevAction.IsEmpty ? null : pPrev,
                    (nuint)prevAction.Length,
                    &raw
                );
                return st == 0u
                    ? SynopResult<Tensor>.Ok(new Tensor(raw))
                    : SynopResult<Tensor>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelModalityPayloadHandle`.</summary>
    public sealed class ModalityPayload : IDisposable
    {
        private IntPtr _handle;

        internal ModalityPayload(IntPtr rawHandle)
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

        ~ModalityPayload()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_modality_payload_free(h);
            }
        }

        public static unsafe SynopResult<ModalityPayload> Create(string kind, Tensor primary)
        {
            if (kind == null)
            {
                return SynopResult<ModalityPayload>.Err(SynopStatus.ErrNullPointer, "kind is null");
            }
            if (primary == null)
            {
                return SynopResult<ModalityPayload>.Err(SynopStatus.ErrNullPointer, "primary is null");
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 256 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsModel.synop_model_modality_payload_new(pKind, primary.RawHandle, &raw);
                return st == 0u
                    ? SynopResult<ModalityPayload>.Ok(new ModalityPayload(raw))
                    : SynopResult<ModalityPayload>.FromLastError(st);
            }
        }

        public unsafe SynopResult<bool> Validate()
        {
            byte ok = 0;
            uint st = NativeMethodsModel.synop_model_modality_payload_validate(_handle, &ok);
            return st == 0u
                ? SynopResult<bool>.Ok(ok != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<string> Kind()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_modality_payload_kind(_handle, buf, cap, len));
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelModalityCodecRegistryHandle`.</summary>
    public sealed class ModalityCodecRegistry : IDisposable
    {
        private IntPtr _handle;

        internal ModalityCodecRegistry(IntPtr rawHandle)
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

        ~ModalityCodecRegistry()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_modality_codec_registry_free(h);
            }
        }

        public static unsafe SynopResult<ModalityCodecRegistry> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_modality_codec_registry_new(&raw);
            return st == 0u
                ? SynopResult<ModalityCodecRegistry>.Ok(new ModalityCodecRegistry(raw))
                : SynopResult<ModalityCodecRegistry>.FromLastError(st);
        }

        public unsafe SynopUnitResult RegisterDenseF32Input(uint id, string kind, uint featureDim)
        {
            if (kind == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "kind is null"));
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 256 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsModel.synop_model_modality_codec_registry_register_dense_f32_input(
                    _handle, id, pKind, featureDim);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<bool> HasInputCodec(string kind)
        {
            if (kind == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "kind is null");
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 256 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            byte has = 0;
            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsModel.synop_model_modality_codec_registry_has_input_codec(
                    _handle, pKind, &has);
                return st == 0u
                    ? SynopResult<bool>.Ok(has != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelPathGlobMatcherHandle`.</summary>
    public sealed class PathGlobMatcher : IDisposable
    {
        private IntPtr _handle;

        internal PathGlobMatcher(IntPtr rawHandle)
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

        ~PathGlobMatcher()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_path_glob_matcher_free(h);
            }
        }

        public static unsafe SynopResult<PathGlobMatcher> Compile(string pattern)
        {
            if (pattern == null)
            {
                return SynopResult<PathGlobMatcher>.Err(SynopStatus.ErrNullPointer, "pattern is null");
            }

            int patLen = Encoding.UTF8.GetByteCount(pattern);
            Span<byte> patBuf = patLen < 256 ? stackalloc byte[patLen + 1] : new byte[patLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(pattern, patBuf);

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pPat = patBuf)
            {
                uint st = NativeMethodsModel.synop_model_path_glob_matcher_new(pPat, &raw);
                return st == 0u
                    ? SynopResult<PathGlobMatcher>.Ok(new PathGlobMatcher(raw))
                    : SynopResult<PathGlobMatcher>.FromLastError(st);
            }
        }

        public unsafe SynopResult<string> Pattern()
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_path_glob_matcher_pattern(_handle, buf, cap, len));
        }

        public unsafe SynopResult<bool> Matches(string path)
        {
            if (path == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "path is null");
            }

            int pathLen = Encoding.UTF8.GetByteCount(path);
            Span<byte> pathBuf = pathLen < 256 ? stackalloc byte[pathLen + 1] : new byte[pathLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(path, pathBuf);

            byte matched = 0;
            fixed (byte* pPath = pathBuf)
            {
                uint st = NativeMethodsModel.synop_model_path_glob_matcher_matches(_handle, pPath, &matched);
                return st == 0u
                    ? SynopResult<bool>.Ok(matched != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelParamTransformHandle`.</summary>
    public sealed class ParamTransform : IDisposable
    {
        private IntPtr _handle;

        internal ParamTransform(IntPtr rawHandle)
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

        ~ParamTransform()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_param_transform_free(h);
            }
        }

        public static unsafe SynopResult<ParamTransform> WeightNorm(
            Tensor magnitudeG,
            sbyte dim = 0,
            float eps = 1e-12f)
        {
            if (magnitudeG == null)
            {
                return SynopResult<ParamTransform>.Err(SynopStatus.ErrNullPointer, "magnitudeG is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_param_transform_weight_norm(
                magnitudeG.RawHandle, dim, eps, &raw);
            return st == 0u
                ? SynopResult<ParamTransform>.Ok(new ParamTransform(raw))
                : SynopResult<ParamTransform>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamTransform> SpectralNorm(
            Tensor uVec,
            byte powerIterations = 1,
            float eps = 1e-12f)
        {
            if (uVec == null)
            {
                return SynopResult<ParamTransform>.Err(SynopStatus.ErrNullPointer, "uVec is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_param_transform_spectral_norm(
                uVec.RawHandle, powerIterations, eps, &raw);
            return st == 0u
                ? SynopResult<ParamTransform>.Ok(new ParamTransform(raw))
                : SynopResult<ParamTransform>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamTransform> SemiStructured2To4(
            Tensor mask2To4,
            byte innerAxis = 1)
        {
            if (mask2To4 == null)
            {
                return SynopResult<ParamTransform>.Err(SynopStatus.ErrNullPointer, "mask2To4 is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_param_transform_semi_structured_2to4(
                mask2To4.RawHandle, innerAxis, &raw);
            return st == 0u
                ? SynopResult<ParamTransform>.Ok(new ParamTransform(raw))
                : SynopResult<ParamTransform>.FromLastError(st);
        }

        public static unsafe SynopResult<ParamTransform> ScaleShift(
            Tensor scale,
            Tensor? shift = null,
            sbyte axis = 0)
        {
            if (scale == null)
            {
                return SynopResult<ParamTransform>.Err(SynopStatus.ErrNullPointer, "scale is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_param_transform_scale_shift(
                scale.RawHandle,
                shift != null ? shift.RawHandle : IntPtr.Zero,
                axis,
                &raw
            );
            return st == 0u
                ? SynopResult<ParamTransform>.Ok(new ParamTransform(raw))
                : SynopResult<ParamTransform>.FromLastError(st);
        }

        public unsafe SynopResult<Tensor> Apply(Tensor weight)
        {
            if (weight == null)
            {
                return SynopResult<Tensor>.Err(SynopStatus.ErrNullPointer, "weight is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_param_transform_apply(_handle, weight.RawHandle, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelWeightKeyMapperHandle`.</summary>
    public sealed class WeightKeyMapper : IDisposable
    {
        private IntPtr _handle;

        internal WeightKeyMapper(IntPtr rawHandle)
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

        ~WeightKeyMapper()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_weight_key_mapper_free(h);
            }
        }

        public static unsafe SynopResult<WeightKeyMapper> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsModel.synop_model_weight_key_mapper_new(&raw);
            return st == 0u
                ? SynopResult<WeightKeyMapper>.Ok(new WeightKeyMapper(raw))
                : SynopResult<WeightKeyMapper>.FromLastError(st);
        }

        public unsafe SynopUnitResult AddExact(string hfKey, string synopKey)
        {
            if (hfKey == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "hfKey is null"));
            }
            if (synopKey == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "synopKey is null"));
            }

            int hfLen = Encoding.UTF8.GetByteCount(hfKey);
            Span<byte> hfBuf = hfLen < 256 ? stackalloc byte[hfLen + 1] : new byte[hfLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(hfKey, hfBuf);

            int syLen = Encoding.UTF8.GetByteCount(synopKey);
            Span<byte> syBuf = syLen < 256 ? stackalloc byte[syLen + 1] : new byte[syLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(synopKey, syBuf);

            fixed (byte* pHf = hfBuf)
            fixed (byte* pSy = syBuf)
            {
                uint st = NativeMethodsModel.synop_model_weight_key_mapper_add_exact(_handle, pHf, pSy);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddPrefix(string hfPrefix, string synopPrefix)
        {
            if (hfPrefix == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "hfPrefix is null"));
            }
            if (synopPrefix == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "synopPrefix is null"));
            }

            int hfLen = Encoding.UTF8.GetByteCount(hfPrefix);
            Span<byte> hfBuf = hfLen < 256 ? stackalloc byte[hfLen + 1] : new byte[hfLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(hfPrefix, hfBuf);

            int syLen = Encoding.UTF8.GetByteCount(synopPrefix);
            Span<byte> syBuf = syLen < 256 ? stackalloc byte[syLen + 1] : new byte[syLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(synopPrefix, syBuf);

            fixed (byte* pHf = hfBuf)
            fixed (byte* pSy = syBuf)
            {
                uint st = NativeMethodsModel.synop_model_weight_key_mapper_add_prefix(_handle, pHf, pSy);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> RuleCount()
        {
            uint count = 0;
            uint st = NativeMethodsModel.synop_model_weight_key_mapper_rule_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<string?> MapHfToSynop(string hfKey)
        {
            if (hfKey == null)
            {
                return SynopResult<string?>.Err(SynopStatus.ErrNullPointer, "hfKey is null");
            }

            int keyLen = Encoding.UTF8.GetByteCount(hfKey);
            Span<byte> keyBuf = keyLen < 256 ? stackalloc byte[keyLen + 1] : new byte[keyLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(hfKey, keyBuf);

            fixed (byte* pKey = keyBuf)
            {
                nuint len = 0;
                byte found = 0;
                uint st = NativeMethodsModel.synop_model_weight_key_mapper_map_hf_to_synop(
                    _handle, pKey, null, 0, &len, &found);
                if (st != 0u)
                {
                    return SynopResult<string?>.FromLastError(st);
                }
                if (found == 0)
                {
                    return SynopResult<string?>.Ok(null);
                }

                int byteLen = checked((int)len);
                Span<byte> outBuf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsModel.synop_model_weight_key_mapper_map_hf_to_synop(
                        _handle, pKey, pOut, (nuint)outBuf.Length, &len, &found);
                    if (st != 0u)
                    {
                        return SynopResult<string?>.FromLastError(st);
                    }
                    if (found == 0)
                    {
                        return SynopResult<string?>.Ok(null);
                    }

                    int actualLen = checked((int)len);
                    string mapped = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pOut, actualLen);
                    return SynopResult<string?>.Ok(mapped);
                }
            }
        }

        public unsafe SynopResult<string?> MapSynopToHf(string synopKey)
        {
            if (synopKey == null)
            {
                return SynopResult<string?>.Err(SynopStatus.ErrNullPointer, "synopKey is null");
            }

            int keyLen = Encoding.UTF8.GetByteCount(synopKey);
            Span<byte> keyBuf = keyLen < 256 ? stackalloc byte[keyLen + 1] : new byte[keyLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(synopKey, keyBuf);

            fixed (byte* pKey = keyBuf)
            {
                nuint len = 0;
                byte found = 0;
                uint st = NativeMethodsModel.synop_model_weight_key_mapper_map_synop_to_hf(
                    _handle, pKey, null, 0, &len, &found);
                if (st != 0u)
                {
                    return SynopResult<string?>.FromLastError(st);
                }
                if (found == 0)
                {
                    return SynopResult<string?>.Ok(null);
                }

                int byteLen = checked((int)len);
                Span<byte> outBuf = byteLen < 256 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsModel.synop_model_weight_key_mapper_map_synop_to_hf(
                        _handle, pKey, pOut, (nuint)outBuf.Length, &len, &found);
                    if (st != 0u)
                    {
                        return SynopResult<string?>.FromLastError(st);
                    }
                    if (found == 0)
                    {
                        return SynopResult<string?>.Ok(null);
                    }

                    int actualLen = checked((int)len);
                    string mapped = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pOut, actualLen);
                    return SynopResult<string?>.Ok(mapped);
                }
            }
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelShardedManifestHandle`.</summary>
    public sealed class ShardedWeightManifest : IDisposable
    {
        private IntPtr _handle;

        internal ShardedWeightManifest(IntPtr rawHandle)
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

        ~ShardedWeightManifest()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_sharded_manifest_free(h);
            }
        }

        /// <summary>Creates a sharded weight manifest from flat 32-byte-per-shard digests.</summary>
        public static unsafe SynopResult<ShardedWeightManifest> Create(
            string formatFamily,
            ReadOnlySpan<string> shardPaths,
            ReadOnlySpan<ulong> shardByteSizes,
            ReadOnlySpan<byte> shardDigestsFlat)
        {
            if (formatFamily == null)
            {
                return SynopResult<ShardedWeightManifest>.Err(SynopStatus.ErrNullPointer, "formatFamily is null");
            }
            if (shardPaths.Length != shardByteSizes.Length || shardDigestsFlat.Length != shardPaths.Length * 32)
            {
                return SynopResult<ShardedWeightManifest>.Err(
                    SynopStatus.ErrInvalidArg,
                    "shardPaths, shardByteSizes, and shardDigestsFlat (32 bytes per shard) must have matching lengths"
                );
            }

            int fmtLen = Encoding.UTF8.GetByteCount(formatFamily);
            Span<byte> fmtBuf = fmtLen < 256 ? stackalloc byte[fmtLen + 1] : new byte[fmtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(formatFamily, fmtBuf);

            PinnedUtf8StringArray pinnedPaths = default;
            try
            {
                if (!PinnedUtf8StringArray.TryPin(shardPaths, out pinnedPaths))
                {
                    return SynopResult<ShardedWeightManifest>.Err(
                        SynopStatus.ErrNullPointer,
                        "shardPaths contains null"
                    );
                }

                IntPtr raw = IntPtr.Zero;
                fixed (byte* pFmt = fmtBuf)
                fixed (ulong* pSizes = shardByteSizes)
                fixed (byte* pDigests = shardDigestsFlat)
                {
                    uint st = NativeMethodsModel.synop_model_sharded_manifest_new(
                        pFmt,
                        pinnedPaths.Pointer,
                        shardByteSizes.IsEmpty ? null : pSizes,
                        shardDigestsFlat.IsEmpty ? null : pDigests,
                        (nuint)shardPaths.Length,
                        &raw
                    );
                    return st == 0u
                        ? SynopResult<ShardedWeightManifest>.Ok(new ShardedWeightManifest(raw))
                        : SynopResult<ShardedWeightManifest>.FromLastError(st);
                }
            }
            finally
            {
                pinnedPaths.Free();
            }
        }

        /// <summary>Creates a sharded weight manifest from per-shard 32-byte digest arrays.</summary>
        public static SynopResult<ShardedWeightManifest> Create(
            string formatFamily,
            ReadOnlySpan<string> shardPaths,
            ReadOnlySpan<ulong> shardByteSizes,
            ReadOnlySpan<byte[]> shardDigests)
        {
            if (shardPaths.Length != shardByteSizes.Length || shardPaths.Length != shardDigests.Length)
            {
                return SynopResult<ShardedWeightManifest>.Err(
                    SynopStatus.ErrInvalidArg,
                    "shardPaths, shardByteSizes, and shardDigests must have equal length"
                );
            }

            byte[] flat = shardDigests.Length > 0 ? new byte[shardDigests.Length * 32] : Array.Empty<byte>();
            for (int i = 0; i < shardDigests.Length; i++)
            {
                byte[] d = shardDigests[i];
                if (d == null || d.Length != 32)
                {
                    return SynopResult<ShardedWeightManifest>.Err(
                        SynopStatus.ErrInvalidArg,
                        "each shard digest must be a non-null 32-byte array"
                    );
                }
                Buffer.BlockCopy(d, 0, flat, i * 32, 32);
            }

            return Create(formatFamily, shardPaths, shardByteSizes, flat);
        }

        public unsafe SynopResult<uint> ShardCount()
        {
            uint count = 0;
            uint st = NativeMethodsModel.synop_model_sharded_manifest_shard_count(_handle, &count);
            return st == 0u
                ? SynopResult<uint>.Ok(count)
                : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> ManifestFingerprint()
        {
            ulong fp = 0;
            uint st = NativeMethodsModel.synop_model_sharded_manifest_fingerprint(_handle, &fp);
            return st == 0u
                ? SynopResult<ulong>.Ok(fp)
                : SynopResult<ulong>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopModelGraphBuilderHandle`.</summary>
    public sealed class ModelGraphBuilder : IDisposable
    {
        private IntPtr _handle;

        internal ModelGraphBuilder(IntPtr rawHandle)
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

        ~ModelGraphBuilder()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsModel.synop_model_graph_builder_free(h);
            }
        }

        public static unsafe SynopResult<ModelGraphBuilder> Create(
            string? modelId = "custom_dag",
            uint hiddenSize = 16u)
        {
            int idLen = (modelId != null && modelId.Length > 0) ? Encoding.UTF8.GetByteCount(modelId) : 0;
            Span<byte> idBuf = idLen > 0
                ? (idLen < 256 ? stackalloc byte[idLen + 1] : new byte[idLen + 1])
                : Span<byte>.Empty;
            if (modelId != null && modelId.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(modelId, idBuf);
            }

            IntPtr raw = IntPtr.Zero;
            fixed (byte* pId = idBuf)
            {
                uint st = NativeMethodsModel.synop_model_graph_builder_new(
                    idLen > 0 ? pId : null,
                    hiddenSize,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelGraphBuilder>.Ok(new ModelGraphBuilder(raw))
                    : SynopResult<ModelGraphBuilder>.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult AddLinearSubnet(
            string role,
            uint inFeatures,
            uint outFeatures,
            ulong seed = 42UL)
        {
            if (role == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "role is null"));
            }

            int roleLen = Encoding.UTF8.GetByteCount(role);
            Span<byte> roleBuf = roleLen < 256 ? stackalloc byte[roleLen + 1] : new byte[roleLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(role, roleBuf);

            fixed (byte* pRole = roleBuf)
            {
                uint st = NativeMethodsModel.synop_model_graph_builder_add_linear_subnet(
                    _handle, pRole, inFeatures, outFeatures, seed);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult ConnectPorts(
            string srcRole,
            string srcPort,
            string dstRole,
            string dstPort)
        {
            if (srcRole == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "srcRole is null"));
            }
            if (srcPort == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "srcPort is null"));
            }
            if (dstRole == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "dstRole is null"));
            }
            if (dstPort == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "dstPort is null"));
            }

            int srLen = Encoding.UTF8.GetByteCount(srcRole);
            Span<byte> srBuf = srLen < 128 ? stackalloc byte[srLen + 1] : new byte[srLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(srcRole, srBuf);

            int spLen = Encoding.UTF8.GetByteCount(srcPort);
            Span<byte> spBuf = spLen < 128 ? stackalloc byte[spLen + 1] : new byte[spLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(srcPort, spBuf);

            int drLen = Encoding.UTF8.GetByteCount(dstRole);
            Span<byte> drBuf = drLen < 128 ? stackalloc byte[drLen + 1] : new byte[drLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dstRole, drBuf);

            int dpLen = Encoding.UTF8.GetByteCount(dstPort);
            Span<byte> dpBuf = dpLen < 128 ? stackalloc byte[dpLen + 1] : new byte[dpLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dstPort, dpBuf);

            fixed (byte* pSr = srBuf)
            fixed (byte* pSp = spBuf)
            fixed (byte* pDr = drBuf)
            fixed (byte* pDp = dpBuf)
            {
                uint st = NativeMethodsModel.synop_model_graph_builder_connect_ports(
                    _handle, pSr, pSp, pDr, pDp);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopUnitResult PinFp32CoordPath(string canonicalPath)
        {
            if (canonicalPath == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "canonicalPath is null"));
            }

            int pathLen = Encoding.UTF8.GetByteCount(canonicalPath);
            Span<byte> pathBuf = pathLen < 256 ? stackalloc byte[pathLen + 1] : new byte[pathLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(canonicalPath, pathBuf);

            fixed (byte* pPath = pathBuf)
            {
                uint st = NativeMethodsModel.synop_model_graph_builder_pin_fp32_coord_path(_handle, pPath);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<ModelTopologyInfo> BuildSummary()
        {
            SynopModelTopologyInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_graph_builder_build_summary(_handle, &raw);
            return st == 0u
                ? SynopResult<ModelTopologyInfo>.Ok(new ModelTopologyInfo(&raw))
                : SynopResult<ModelTopologyInfo>.FromLastError(st);
        }
    }

    // ============================================================================
    // 6. Stateless Model Operations & Full 138-Symbol Architecture Catalog
    // ============================================================================

    /// <summary>
    /// Stateless managed operations for Layer 4 `synop-model`: precision scopes &amp; presets,
    /// QAT STE policies, KV-cache precision validation, multimodal hashing &amp; bridges,
    /// BLAKE2b-256, GPT-2 byte-to-unicode table, JSON kind parser, builtin recipes, and catalog.
    /// </summary>
    public static class ModelOps
    {
        public static unsafe SynopResult<ModelPrecisionScopeInfo> PrecisionScopeFromDType(string forwardDType)
        {
            if (forwardDType == null)
            {
                return SynopResult<ModelPrecisionScopeInfo>.Err(
                    SynopStatus.ErrNullPointer,
                    "forwardDType is null"
                );
            }

            int dtLen = Encoding.UTF8.GetByteCount(forwardDType);
            Span<byte> dtBuf = dtLen < 128 ? stackalloc byte[dtLen + 1] : new byte[dtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(forwardDType, dtBuf);

            SynopModelPrecisionScopeInfoNative raw = default;
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsModel.synop_model_precision_scope_from_dtype(pDt, &raw);
                return st == 0u
                    ? SynopResult<ModelPrecisionScopeInfo>.Ok(new ModelPrecisionScopeInfo(&raw))
                    : SynopResult<ModelPrecisionScopeInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<nuint> QuantRecipePresetCount()
        {
            nuint count = 0;
            uint st = NativeMethodsModel.synop_model_quant_recipe_preset_count(&count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public static unsafe SynopResult<string> QuantRecipePresetAt(nuint index)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_quant_recipe_preset_at(index, buf, cap, len));
        }

        public static SynopResult<string[]> AllQuantRecipePresets()
        {
            SynopResult<nuint> countRes = QuantRecipePresetCount();
            if (countRes.IsErr)
            {
                return SynopResult<string[]>.Err(countRes.Error);
            }

            int count = checked((int)countRes.Value);
            string[] presets = new string[count];
            for (int i = 0; i < count; i++)
            {
                SynopResult<string> nameRes = QuantRecipePresetAt((nuint)i);
                if (nameRes.IsErr)
                {
                    return SynopResult<string[]>.Err(nameRes.Error);
                }
                presets[i] = nameRes.Value;
            }
            return SynopResult<string[]>.Ok(presets);
        }

        public static unsafe SynopResult<ModelQatStePolicyInfo> QatStePolicyInit(
            bool dualAxis = false,
            bool stochasticBwdRounding = false,
            bool clampGradOutsideRange = true)
        {
            SynopModelQatStePolicyInfoNative raw = default;
            uint st = NativeMethodsModel.synop_model_qat_ste_policy_init(
                dualAxis,
                stochasticBwdRounding,
                clampGradOutsideRange,
                &raw
            );
            return st == 0u
                ? SynopResult<ModelQatStePolicyInfo>.Ok(new ModelQatStePolicyInfo(raw))
                : SynopResult<ModelQatStePolicyInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<ModelKvCachePrecisionInfo> KvCachePrecisionSpecValidate(
            string kDType,
            string vDType,
            string? scaleDType = "f32",
            string? descaleGranularity = "per_head",
            string? kScaling = "per_channel",
            string? vScaling = "per_channel",
            bool allowFp8QkGemm = false,
            bool forceFp32SoftmaxLse = true,
            ushort quantGroupSize = 128)
        {
            if (kDType == null)
            {
                return SynopResult<ModelKvCachePrecisionInfo>.Err(SynopStatus.ErrNullPointer, "kDType is null");
            }
            if (vDType == null)
            {
                return SynopResult<ModelKvCachePrecisionInfo>.Err(SynopStatus.ErrNullPointer, "vDType is null");
            }

            int kdLen = Encoding.UTF8.GetByteCount(kDType);
            Span<byte> kdBuf = kdLen < 64 ? stackalloc byte[kdLen + 1] : new byte[kdLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kDType, kdBuf);

            int vdLen = Encoding.UTF8.GetByteCount(vDType);
            Span<byte> vdBuf = vdLen < 64 ? stackalloc byte[vdLen + 1] : new byte[vdLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(vDType, vdBuf);

            int sdLen = (scaleDType != null && scaleDType.Length > 0) ? Encoding.UTF8.GetByteCount(scaleDType) : 0;
            Span<byte> sdBuf = sdLen > 0
                ? (sdLen < 64 ? stackalloc byte[sdLen + 1] : new byte[sdLen + 1])
                : Span<byte>.Empty;
            if (scaleDType != null && scaleDType.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(scaleDType, sdBuf);
            }

            int dgLen = (descaleGranularity != null && descaleGranularity.Length > 0)
                ? Encoding.UTF8.GetByteCount(descaleGranularity)
                : 0;
            Span<byte> dgBuf = dgLen > 0
                ? (dgLen < 64 ? stackalloc byte[dgLen + 1] : new byte[dgLen + 1])
                : Span<byte>.Empty;
            if (descaleGranularity != null && descaleGranularity.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(descaleGranularity, dgBuf);
            }

            int ksLen = (kScaling != null && kScaling.Length > 0) ? Encoding.UTF8.GetByteCount(kScaling) : 0;
            Span<byte> ksBuf = ksLen > 0
                ? (ksLen < 64 ? stackalloc byte[ksLen + 1] : new byte[ksLen + 1])
                : Span<byte>.Empty;
            if (kScaling != null && kScaling.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(kScaling, ksBuf);
            }

            int vsLen = (vScaling != null && vScaling.Length > 0) ? Encoding.UTF8.GetByteCount(vScaling) : 0;
            Span<byte> vsBuf = vsLen > 0
                ? (vsLen < 64 ? stackalloc byte[vsLen + 1] : new byte[vsLen + 1])
                : Span<byte>.Empty;
            if (vScaling != null && vScaling.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(vScaling, vsBuf);
            }

            SynopModelKvCachePrecisionInfoNative raw = default;
            fixed (byte* pKd = kdBuf)
            fixed (byte* pVd = vdBuf)
            fixed (byte* pSd = sdBuf)
            fixed (byte* pDg = dgBuf)
            fixed (byte* pKs = ksBuf)
            fixed (byte* pVs = vsBuf)
            {
                uint st = NativeMethodsModel.synop_model_kv_cache_precision_spec_validate(
                    pKd,
                    pVd,
                    sdLen > 0 ? pSd : null,
                    dgLen > 0 ? pDg : null,
                    ksLen > 0 ? pKs : null,
                    vsLen > 0 ? pVs : null,
                    allowFp8QkGemm,
                    forceFp32SoftmaxLse,
                    quantGroupSize,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelKvCachePrecisionInfo>.Ok(new ModelKvCachePrecisionInfo(&raw))
                    : SynopResult<ModelKvCachePrecisionInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<bool> ModalityRequiresFp32Coords(string kind)
        {
            if (kind == null)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrNullPointer, "kind is null");
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 128 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            byte isRequired = 0;
            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsModel.synop_model_modality_requires_fp32_coords(pKind, &isRequired);
                return st == 0u
                    ? SynopResult<bool>.Ok(isRequired != 0)
                    : SynopResult<bool>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<byte[]> ModalityHash(
            string kind,
            uint codecId,
            ReadOnlySpan<long> shape,
            string dtypeName,
            ReadOnlySpan<byte> rawBytes)
        {
            if (kind == null)
            {
                return SynopResult<byte[]>.Err(SynopStatus.ErrNullPointer, "kind is null");
            }
            if (dtypeName == null)
            {
                return SynopResult<byte[]>.Err(SynopStatus.ErrNullPointer, "dtypeName is null");
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 128 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            int dtLen = Encoding.UTF8.GetByteCount(dtypeName);
            Span<byte> dtBuf = dtLen < 128 ? stackalloc byte[dtLen + 1] : new byte[dtLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(dtypeName, dtBuf);

            byte[] digest = new byte[32];
            fixed (byte* pKind = kindBuf)
            fixed (long* pShape = shape)
            fixed (byte* pDt = dtBuf)
            fixed (byte* pRaw = rawBytes)
            fixed (byte* pDigest = digest)
            {
                uint st = NativeMethodsModel.synop_model_modality_hash(
                    pKind,
                    codecId,
                    shape.IsEmpty ? null : pShape,
                    (nuint)shape.Length,
                    pDt,
                    rawBytes.IsEmpty ? null : pRaw,
                    (nuint)rawBytes.Length,
                    pDigest
                );
                return st == 0u
                    ? SynopResult<byte[]>.Ok(digest)
                    : SynopResult<byte[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<byte[]> Blake2b256(
            ReadOnlySpan<byte> data,
            ReadOnlySpan<byte> personalization16 = default)
        {
            if (!personalization16.IsEmpty && personalization16.Length != 16)
            {
                return SynopResult<byte[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "personalization16 must be empty or exactly 16 bytes"
                );
            }

            byte[] digest = new byte[32];
            fixed (byte* pData = data)
            fixed (byte* pPers = personalization16)
            fixed (byte* pDigest = digest)
            {
                uint st = NativeMethodsModel.synop_model_blake2b_256(
                    data.IsEmpty ? null : pData,
                    (nuint)data.Length,
                    personalization16.IsEmpty ? null : pPers,
                    pDigest
                );
                return st == 0u
                    ? SynopResult<byte[]>.Ok(digest)
                    : SynopResult<byte[]>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ModelModalitySpanHeaderInfo> ModalitySpanHeaderInit(
            uint tokenOffset,
            uint tokenLen,
            string? encoderRole = "vision_encoder",
            string? kind = "vision",
            byte flags = 0)
        {
            int erLen = (encoderRole != null && encoderRole.Length > 0) ? Encoding.UTF8.GetByteCount(encoderRole) : 0;
            Span<byte> erBuf = erLen > 0
                ? (erLen < 128 ? stackalloc byte[erLen + 1] : new byte[erLen + 1])
                : Span<byte>.Empty;
            if (encoderRole != null && encoderRole.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(encoderRole, erBuf);
            }

            int kindLen = (kind != null && kind.Length > 0) ? Encoding.UTF8.GetByteCount(kind) : 0;
            Span<byte> kindBuf = kindLen > 0
                ? (kindLen < 128 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1])
                : Span<byte>.Empty;
            if (kind != null && kind.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);
            }

            SynopModelModalitySpanHeaderInfoNative raw = default;
            fixed (byte* pEr = erBuf)
            fixed (byte* pKind = kindBuf)
            {
                uint st = NativeMethodsModel.synop_model_modality_span_header_init(
                    tokenOffset,
                    tokenLen,
                    erLen > 0 ? pEr : null,
                    kindLen > 0 ? pKind : null,
                    flags,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelModalitySpanHeaderInfo>.Ok(new ModelModalitySpanHeaderInfo(&raw))
                    : SynopResult<ModelModalitySpanHeaderInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<ModelEncoderProjectorBridgeInfo> EncoderProjectorBridgeInit(
            string kind,
            string encoderRole,
            string targetRole,
            uint outputDim,
            string? projectorRole = null,
            bool requiresFp32Coords = false)
        {
            if (kind == null)
            {
                return SynopResult<ModelEncoderProjectorBridgeInfo>.Err(SynopStatus.ErrNullPointer, "kind is null");
            }
            if (encoderRole == null)
            {
                return SynopResult<ModelEncoderProjectorBridgeInfo>.Err(
                    SynopStatus.ErrNullPointer,
                    "encoderRole is null"
                );
            }
            if (targetRole == null)
            {
                return SynopResult<ModelEncoderProjectorBridgeInfo>.Err(
                    SynopStatus.ErrNullPointer,
                    "targetRole is null"
                );
            }

            int kindLen = Encoding.UTF8.GetByteCount(kind);
            Span<byte> kindBuf = kindLen < 128 ? stackalloc byte[kindLen + 1] : new byte[kindLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(kind, kindBuf);

            int erLen = Encoding.UTF8.GetByteCount(encoderRole);
            Span<byte> erBuf = erLen < 128 ? stackalloc byte[erLen + 1] : new byte[erLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(encoderRole, erBuf);

            int trLen = Encoding.UTF8.GetByteCount(targetRole);
            Span<byte> trBuf = trLen < 128 ? stackalloc byte[trLen + 1] : new byte[trLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(targetRole, trBuf);

            int prLen = (projectorRole != null && projectorRole.Length > 0)
                ? Encoding.UTF8.GetByteCount(projectorRole)
                : 0;
            Span<byte> prBuf = prLen > 0
                ? (prLen < 128 ? stackalloc byte[prLen + 1] : new byte[prLen + 1])
                : Span<byte>.Empty;
            if (projectorRole != null && projectorRole.Length > 0)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(projectorRole, prBuf);
            }

            SynopModelEncoderProjectorBridgeInfoNative raw = default;
            fixed (byte* pKind = kindBuf)
            fixed (byte* pEr = erBuf)
            fixed (byte* pTr = trBuf)
            fixed (byte* pPr = prBuf)
            {
                uint st = NativeMethodsModel.synop_model_encoder_projector_bridge_init(
                    pKind,
                    pEr,
                    pTr,
                    outputDim,
                    prLen > 0 ? pPr : null,
                    requiresFp32Coords,
                    &raw
                );
                return st == 0u
                    ? SynopResult<ModelEncoderProjectorBridgeInfo>.Ok(new ModelEncoderProjectorBridgeInfo(&raw))
                    : SynopResult<ModelEncoderProjectorBridgeInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<string> Gpt2ByteToUnicodeAt(byte byteVal)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_gpt2_byte_to_unicode_at(byteVal, buf, cap, len));
        }

        public static unsafe SynopResult<string> ParseJsonKind(string json)
        {
            if (json == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "json is null");
            }

            int jsLen = Encoding.UTF8.GetByteCount(json);
            Span<byte> jsBuf = jsLen < 512 ? stackalloc byte[jsLen + 1] : new byte[jsLen + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(json, jsBuf);

            fixed (byte* pJs = jsBuf)
            {
                nuint len = 0;
                uint st = NativeMethodsModel.synop_model_parse_json_kind(pJs, null, 0, &len);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }

                int byteLen = checked((int)len);
                Span<byte> outBuf = byteLen < 128 ? stackalloc byte[byteLen + 1] : new byte[byteLen + 1];
                fixed (byte* pOut = outBuf)
                {
                    st = NativeMethodsModel.synop_model_parse_json_kind(pJs, pOut, (nuint)outBuf.Length, &len);
                    if (st != 0u)
                    {
                        return SynopResult<string>.FromLastError(st);
                    }

                    int actualLen = checked((int)len);
                    string kind = actualLen == 0 ? string.Empty : Encoding.UTF8.GetString(pOut, actualLen);
                    return SynopResult<string>.Ok(kind);
                }
            }
        }

        public static unsafe SynopResult<nuint> BuiltinRecipeCount()
        {
            nuint count = 0;
            uint st = NativeMethodsModel.synop_model_builtin_recipe_count(&count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public static unsafe SynopResult<string> BuiltinRecipeFamilyAt(nuint index)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_builtin_recipe_family_at(index, buf, cap, len));
        }

        public static unsafe SynopResult<nuint> BuiltinRecipeModelTypeCount(nuint recipeIndex)
        {
            nuint count = 0;
            uint st = NativeMethodsModel.synop_model_builtin_recipe_model_type_count(recipeIndex, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public static unsafe SynopResult<string> BuiltinRecipeModelTypeAt(nuint recipeIndex, nuint typeIndex)
        {
            return ModelFfiHelpers.QueryCstr((buf, cap, len) =>
                NativeMethodsModel.synop_model_builtin_recipe_model_type_at(recipeIndex, typeIndex, buf, cap, len));
        }

        public static SynopResult<RecipeSpec[]> BuiltinRecipeSpecs()
        {
            SynopResult<nuint> countRes = BuiltinRecipeCount();
            if (countRes.IsErr)
            {
                return SynopResult<RecipeSpec[]>.Err(countRes.Error);
            }

            int recipeCount = checked((int)countRes.Value);
            RecipeSpec[] specs = new RecipeSpec[recipeCount];
            for (int i = 0; i < recipeCount; i++)
            {
                SynopResult<string> famRes = BuiltinRecipeFamilyAt((nuint)i);
                if (famRes.IsErr)
                {
                    return SynopResult<RecipeSpec[]>.Err(famRes.Error);
                }

                SynopResult<nuint> mtCountRes = BuiltinRecipeModelTypeCount((nuint)i);
                if (mtCountRes.IsErr)
                {
                    return SynopResult<RecipeSpec[]>.Err(mtCountRes.Error);
                }

                int mtCount = checked((int)mtCountRes.Value);
                string[] types = new string[mtCount];
                for (int j = 0; j < mtCount; j++)
                {
                    SynopResult<string> mtRes = BuiltinRecipeModelTypeAt((nuint)i, (nuint)j);
                    if (mtRes.IsErr)
                    {
                        return SynopResult<RecipeSpec[]>.Err(mtRes.Error);
                    }
                    types[j] = mtRes.Value;
                }

                specs[i] = new RecipeSpec(famRes.Value, types);
            }
            return SynopResult<RecipeSpec[]>.Ok(specs);
        }

        public static unsafe SynopResult<ModelArchitectureCatalog> ArchitectureCatalog()
        {
            SynopModelArchitectureCatalogNative raw = default;
            uint st = NativeMethodsModel.synop_model_architecture_catalog(&raw);
            return st == 0u
                ? SynopResult<ModelArchitectureCatalog>.Ok(new ModelArchitectureCatalog(raw))
                : SynopResult<ModelArchitectureCatalog>.FromLastError(st);
        }
    }
}
