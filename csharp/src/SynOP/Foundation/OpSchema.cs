using System;
using System.Text;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Foundation
{
    public readonly struct OpDescriptorInfo
    {
        public readonly uint Opcode;
        public readonly uint ArityIn;
        public readonly uint ArityOut;
        public readonly uint ArgCount;
        public readonly uint ReturnCount;
        public readonly ulong Flags;
        public readonly string Name;
        public readonly string QualifiedName;
        public readonly string OpNamespace;
        public readonly string Domain;
        public readonly string AdjointPolicy;
        public readonly string Doc;

        internal unsafe OpDescriptorInfo(SynopOpDescriptorInfoNative* raw)
        {
            Opcode = raw->Opcode;
            ArityIn = raw->ArityIn;
            ArityOut = raw->ArityOut;
            ArgCount = raw->ArgCount;
            ReturnCount = raw->ReturnCount;
            Flags = raw->Flags;
            Name = NativeMethodsFoundation.DecodeFixedUtf8(raw->Name, 64);
            QualifiedName = NativeMethodsFoundation.DecodeFixedUtf8(raw->QualifiedName, 96);
            OpNamespace = NativeMethodsFoundation.DecodeFixedUtf8(raw->OpNamespace, 32);
            Domain = NativeMethodsFoundation.DecodeFixedUtf8(raw->Domain, 48);
            AdjointPolicy = NativeMethodsFoundation.DecodeFixedUtf8(raw->AdjointPolicy, 64);
            Doc = NativeMethodsFoundation.DecodeFixedUtf8(raw->Doc, 256);
        }
    }

    public readonly struct OpNumericPolicyInfo
    {
        public readonly ulong LowPrecAllowMask;
        public readonly uint Fp32CoordOperandMask;
        public readonly string InputPromoteRule;
        public readonly string CoordAndAuxGuard;
        public readonly string FwdAccumDType;
        public readonly string BwdAccumDType;
        public readonly string MinReduceDType;

        internal unsafe OpNumericPolicyInfo(SynopOpNumericPolicyInfoNative* raw)
        {
            LowPrecAllowMask = raw->LowPrecAllowMask;
            Fp32CoordOperandMask = raw->Fp32CoordOperandMask;
            InputPromoteRule = NativeMethodsFoundation.DecodeFixedUtf8(raw->InputPromoteRule, 48);
            CoordAndAuxGuard = NativeMethodsFoundation.DecodeFixedUtf8(raw->CoordAndAuxGuard, 48);
            FwdAccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->FwdAccumDType, 32);
            BwdAccumDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->BwdAccumDType, 32);
            MinReduceDType = NativeMethodsFoundation.DecodeFixedUtf8(raw->MinReduceDType, 32);
        }
    }

    public readonly struct OpDetailsInfo
    {
        public readonly uint Opcode;
        public readonly uint ArgCount;
        public readonly uint ReturnCount;
        public readonly string Name;
        public readonly string QualifiedName;
        public readonly string Domain;
        public readonly string AdjointPolicy;
        public readonly string ArgsSummary;
        public readonly string ReturnsSummary;
        public readonly string Doc;

        internal unsafe OpDetailsInfo(SynopOpDetailsInfoNative* raw)
        {
            Opcode = raw->Opcode;
            ArgCount = raw->ArgCount;
            ReturnCount = raw->ReturnCount;
            Name = NativeMethodsFoundation.DecodeFixedUtf8(raw->Name, 64);
            QualifiedName = NativeMethodsFoundation.DecodeFixedUtf8(raw->QualifiedName, 96);
            Domain = NativeMethodsFoundation.DecodeFixedUtf8(raw->Domain, 48);
            AdjointPolicy = NativeMethodsFoundation.DecodeFixedUtf8(raw->AdjointPolicy, 64);
            ArgsSummary = NativeMethodsFoundation.DecodeFixedUtf8(raw->ArgsSummary, 256);
            ReturnsSummary = NativeMethodsFoundation.DecodeFixedUtf8(raw->ReturnsSummary, 256);
            Doc = NativeMethodsFoundation.DecodeFixedUtf8(raw->Doc, 256);
        }
    }

    public readonly struct InferredTensorMeta
    {
        public readonly long[] Dims;
        public readonly uint Rank;
        public readonly string Format;

        internal unsafe InferredTensorMeta(SynopInferredTensorMetaNative* raw)
        {
            uint rank = raw->Rank <= 8u ? raw->Rank : 8u;
            Rank = rank;
            long[] dims = new long[rank];
            for (int i = 0; i < (int)rank; i++)
            {
                dims[i] = raw->Dims[i];
            }
            Dims = dims;
            Format = NativeMethodsFoundation.DecodeFixedUtf8(raw->Format, 64);
        }
    }

    public readonly struct CompileContextCheck
    {
        public readonly string Stance;
        public readonly string ExecMode;
        public readonly string SdpaPref;
        public readonly string DenormalMode;
        public readonly bool AllowsRecompile;
        public readonly bool IsLazy;

        internal unsafe CompileContextCheck(SynopCompileContextCheckNative* raw)
        {
            Stance = NativeMethodsFoundation.DecodeFixedUtf8(raw->Stance, 32);
            ExecMode = NativeMethodsFoundation.DecodeFixedUtf8(raw->ExecMode, 32);
            SdpaPref = NativeMethodsFoundation.DecodeFixedUtf8(raw->SdpaPref, 32);
            DenormalMode = NativeMethodsFoundation.DecodeFixedUtf8(raw->DenormalMode, 32);
            AllowsRecompile = raw->AllowsRecompile != 0;
            IsLazy = raw->IsLazy != 0;
        }
    }

    public readonly struct OpSchemaSlotCatalog
    {
        public readonly uint SchemaAbiVersion;
        public readonly uint CoreOpTableLen;
        public readonly uint CoreOpSlotsLen;
        public readonly uint ActiveSlotCount;
        public readonly uint PathIdBytes;
        public readonly uint RegionIdBytes;
        public readonly uint ShardingSpecIdBytes;
        public readonly uint SymDimIdBytes;
        public readonly uint AliasGroupIdBytes;

        internal OpSchemaSlotCatalog(SynopOpSchemaSlotCatalogNative raw)
        {
            SchemaAbiVersion = raw.SchemaAbiVersion;
            CoreOpTableLen = raw.CoreOpTableLen;
            CoreOpSlotsLen = raw.CoreOpSlotsLen;
            ActiveSlotCount = raw.ActiveSlotCount;
            PathIdBytes = raw.PathIdBytes;
            RegionIdBytes = raw.RegionIdBytes;
            ShardingSpecIdBytes = raw.ShardingSpecIdBytes;
            SymDimIdBytes = raw.SymDimIdBytes;
            AliasGroupIdBytes = raw.AliasGroupIdBytes;
        }
    }

    /// <summary>
    /// Managed wrapper for `synop-opschema`: SSOT core op registry, 5-axis numeric policy,
    /// op details, shape/format meta inference, compile context checks, and slot catalog.
    /// </summary>
    public static class OpSchema
    {
        public static uint TotalDefinedCoreOps() => NativeMethodsFoundation.synop_opschema_total_defined_core_ops();

        public static nuint ListCount() => NativeMethodsFoundation.synop_opschema_list_count();

        public static unsafe SynopResult<OpDescriptorInfo> GetAt(nuint index)
        {
            SynopOpDescriptorInfoNative raw = default;
            uint st = NativeMethodsFoundation.synop_opschema_get_at(index, &raw);
            return st == 0u
                ? SynopResult<OpDescriptorInfo>.Ok(new OpDescriptorInfo(&raw))
                : SynopResult<OpDescriptorInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<OpDescriptorInfo[]> ListOps()
        {
            int count = checked((int)NativeMethodsFoundation.synop_opschema_list_count());
            OpDescriptorInfo[] ops = new OpDescriptorInfo[count];
            SynopOpDescriptorInfoNative raw = default;
            for (int i = 0; i < count; i++)
            {
                uint st = NativeMethodsFoundation.synop_opschema_get_at((nuint)i, &raw);
                if (st != 0u) return SynopResult<OpDescriptorInfo[]>.FromLastError(st);
                ops[i] = new OpDescriptorInfo(&raw);
            }
            return SynopResult<OpDescriptorInfo[]>.Ok(ops);
        }

        public static unsafe SynopResult<OpDescriptorInfo> GetOp(uint opcode)
        {
            SynopOpDescriptorInfoNative raw = default;
            uint st = NativeMethodsFoundation.synop_opschema_get_op(opcode, &raw);
            return st == 0u
                ? SynopResult<OpDescriptorInfo>.Ok(new OpDescriptorInfo(&raw))
                : SynopResult<OpDescriptorInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<OpDescriptorInfo> GetOpByName(string name)
        {
            if (name == null)
            {
                return SynopResult<OpDescriptorInfo>.Err(SynopStatus.ErrNullPointer, "name is null");
            }
            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            SynopOpDescriptorInfoNative raw = default;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsFoundation.synop_opschema_get_op_by_name(pName, &raw);
                return st == 0u
                    ? SynopResult<OpDescriptorInfo>.Ok(new OpDescriptorInfo(&raw))
                    : SynopResult<OpDescriptorInfo>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<OpNumericPolicyInfo> GetNumericPolicy(uint opcode)
        {
            SynopOpNumericPolicyInfoNative raw = default;
            uint st = NativeMethodsFoundation.synop_opschema_get_numeric_policy(opcode, &raw);
            return st == 0u
                ? SynopResult<OpNumericPolicyInfo>.Ok(new OpNumericPolicyInfo(&raw))
                : SynopResult<OpNumericPolicyInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<OpDetailsInfo> GetOpDetails(uint opcode)
        {
            SynopOpDetailsInfoNative raw = default;
            uint st = NativeMethodsFoundation.synop_opschema_get_op_details(opcode, &raw);
            return st == 0u
                ? SynopResult<OpDetailsInfo>.Ok(new OpDetailsInfo(&raw))
                : SynopResult<OpDetailsInfo>.FromLastError(st);
        }

        /// <summary>
        /// Infers output tensor shapes and storage formats for a core op given flat ranks, dims, and dtype names.
        /// Packs all UTF-8 dtype strings into a single contiguous buffer for zero-GCHandle IL2CPP-safe pinning.
        /// </summary>
        public static unsafe SynopResult<InferredTensorMeta[]> InferCoreOpMeta(
            uint opcode,
            ReadOnlySpan<nuint> inputRanks,
            ReadOnlySpan<long> inputDimsFlat,
            ReadOnlySpan<string> inputDtypes)
        {
            if (inputRanks.Length != inputDtypes.Length)
            {
                return SynopResult<InferredTensorMeta[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "inputRanks and inputDtypes must have equal length"
                );
            }

            int inputCount = inputDtypes.Length;
            int totalUtf8Bytes = 0;
            for (int i = 0; i < inputCount; i++)
            {
                if (inputDtypes[i] == null)
                {
                    return SynopResult<InferredTensorMeta[]>.Err(
                        SynopStatus.ErrNullPointer,
                        "inputDtypes element is null"
                    );
                }
                totalUtf8Bytes += Encoding.UTF8.GetByteCount(inputDtypes[i]) + 1;
            }

            int packedLen = totalUtf8Bytes > 0 ? totalUtf8Bytes : 1;
            Span<byte> packedUtf8 = packedLen <= 512 ? stackalloc byte[packedLen] : new byte[packedLen];
            Span<int> offsets = inputCount <= 32 ? stackalloc int[inputCount] : new int[inputCount];
            Span<IntPtr> dtypePtrSpan = inputCount <= 32 ? stackalloc IntPtr[inputCount] : new IntPtr[inputCount];

            int cursor = 0;
            for (int i = 0; i < inputCount; i++)
            {
                offsets[i] = cursor;
                int written = NativeMethodsFoundation.WriteUtf8NullTerminated(
                    inputDtypes[i],
                    packedUtf8.Slice(cursor)
                );
                cursor += written + 1;
            }

            SynopInferredTensorMetaNative* outBuf = stackalloc SynopInferredTensorMetaNative[4];
            nuint outCount = 0;

            fixed (nuint* pRanks = inputRanks)
            fixed (long* pDims = inputDimsFlat)
            fixed (byte* pPacked = packedUtf8)
            fixed (IntPtr* pDtypePtrs = dtypePtrSpan)
            {
                for (int i = 0; i < inputCount; i++)
                {
                    pDtypePtrs[i] = (IntPtr)(pPacked + offsets[i]);
                }

                uint st = NativeMethodsFoundation.synop_opschema_infer_core_op_meta(
                    opcode,
                    (nuint)inputCount,
                    pRanks,
                    pDims,
                    (nuint)inputDimsFlat.Length,
                    inputCount > 0 ? (byte**)pDtypePtrs : null,
                    outBuf,
                    4,
                    &outCount
                );
                if (st != 0u) return SynopResult<InferredTensorMeta[]>.FromLastError(st);

                int n = checked((int)outCount);
                InferredTensorMeta[] result = new InferredTensorMeta[n];
                for (int i = 0; i < n; i++)
                {
                    result[i] = new InferredTensorMeta(&outBuf[i]);
                }
                return SynopResult<InferredTensorMeta[]>.Ok(result);
            }
        }

        public static SynopResult<InferredTensorMeta[]> InferCoreOpMeta(
            uint opcode,
            ReadOnlySpan<long[]> inputShapes,
            ReadOnlySpan<string> inputDtypes)
        {
            if (inputShapes.Length != inputDtypes.Length)
            {
                return SynopResult<InferredTensorMeta[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "inputShapes and inputDtypes must have equal length"
                );
            }

            int inputCount = inputShapes.Length;
            int totalDims = 0;
            for (int i = 0; i < inputCount; i++)
            {
                if (inputShapes[i] == null)
                {
                    return SynopResult<InferredTensorMeta[]>.Err(
                        SynopStatus.ErrNullPointer,
                        "inputShapes element is null"
                    );
                }
                totalDims += inputShapes[i].Length;
            }

            Span<nuint> ranks = inputCount <= 32 ? stackalloc nuint[inputCount] : new nuint[inputCount];
            Span<long> dimsFlat = totalDims <= 64 ? stackalloc long[totalDims] : new long[totalDims];
            int cursor = 0;
            for (int i = 0; i < inputCount; i++)
            {
                long[] shape = inputShapes[i];
                ranks[i] = (nuint)shape.Length;
                for (int j = 0; j < shape.Length; j++)
                {
                    dimsFlat[cursor++] = shape[j];
                }
            }

            return InferCoreOpMeta(opcode, ranks, dimsFlat, inputDtypes);
        }

        public static unsafe SynopResult<CompileContextCheck> CheckCompileContext(
            string? stance = "default",
            string? execMode = "eager",
            string? sdpaPref = "auto",
            bool flushDenormals = false,
            uint frameCount = 0u,
            uint accumCount = 0u)
        {
            int stBytes = stance != null ? Encoding.UTF8.GetByteCount(stance) + 1 : 0;
            Span<byte> stBuf = stBytes <= 256 ? stackalloc byte[stBytes] : new byte[stBytes];
            if (stance != null) NativeMethodsFoundation.WriteUtf8NullTerminated(stance, stBuf);

            int emBytes = execMode != null ? Encoding.UTF8.GetByteCount(execMode) + 1 : 0;
            Span<byte> emBuf = emBytes <= 256 ? stackalloc byte[emBytes] : new byte[emBytes];
            if (execMode != null) NativeMethodsFoundation.WriteUtf8NullTerminated(execMode, emBuf);

            int spBytes = sdpaPref != null ? Encoding.UTF8.GetByteCount(sdpaPref) + 1 : 0;
            Span<byte> spBuf = spBytes <= 256 ? stackalloc byte[spBytes] : new byte[spBytes];
            if (sdpaPref != null) NativeMethodsFoundation.WriteUtf8NullTerminated(sdpaPref, spBuf);

            SynopCompileContextCheckNative raw = default;
            fixed (byte* pSt = stBuf)
            fixed (byte* pEm = emBuf)
            fixed (byte* pSp = spBuf)
            {
                uint st = NativeMethodsFoundation.synop_opschema_check_compile_context(
                    stance != null ? pSt : null,
                    execMode != null ? pEm : null,
                    sdpaPref != null ? pSp : null,
                    flushDenormals,
                    frameCount,
                    accumCount,
                    &raw
                );
                return st == 0u
                    ? SynopResult<CompileContextCheck>.Ok(new CompileContextCheck(&raw))
                    : SynopResult<CompileContextCheck>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<OpSchemaSlotCatalog> SlotCatalog()
        {
            SynopOpSchemaSlotCatalogNative raw = default;
            uint st = NativeMethodsFoundation.synop_opschema_slot_catalog(&raw);
            return st == 0u
                ? SynopResult<OpSchemaSlotCatalog>.Ok(new OpSchemaSlotCatalog(raw))
                : SynopResult<OpSchemaSlotCatalog>.FromLastError(st);
        }
    }
}
