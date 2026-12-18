using System;
using System.Runtime.InteropServices;

namespace SynOP.Native
{
    // ============================================================================
    // Interop Axis 1: `synop-translate` Fixed-Layout C99 POD Structs (2 structs)
    // ============================================================================

    /// <summary>Exact 48-byte C99 POD matching SynopEquivalenceReport (SYNOP_STATIC_ASSERT == 48).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopEquivalenceReport
    {
        public uint Passed;
        public uint _pad0;
        public ulong NumElements;
        public ulong NonFiniteCount;
        public double MaxAbsErr;
        public double MaxRelErr;
        public double CosineSimilarity;
    }

    /// <summary>Exact 32-byte C99 POD matching SynopHubCertSummary (SYNOP_STATIC_ASSERT == 32).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SynopHubCertSummary
    {
        public uint Certified;
        public uint AllFinite;
        public uint GradCheckPassed;
        public uint NormHasCritical;
        public ulong DimsTestedCount;
        public double GradMaxRelErr;
    }

    /// <summary>
    /// Interop Axis 1 P/Invoke declarations over Pure C99 `synop_c_translate.h` (`libsynop_ffi`).
    /// Covers 100.0% of `synop-translate` (20 C99 functions, 2 POD structs, and `synop_string_free`)
    /// with strictly blittable signatures for Unity Mono, Unity IL2CPP AOT, and .NET 8+.
    /// </summary>
    internal static unsafe class NativeMethodsTranslate
    {
        static NativeMethodsTranslate()
        {
            SynopNativeLib.EnsureInitialized();
        }

        // ============================================================================
        // Owned UTF-8 C String Deallocator (`synop_c.h`)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_string_free", ExactSpelling = true)]
        internal static extern void synop_string_free(IntPtr ptr);

        // ============================================================================
        // 1. Catalogs & Central Hub Canonical IR Transpilation (8 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_supported_dialects_json", ExactSpelling = true)]
        internal static extern uint synop_translate_supported_dialects_json(IntPtr* outJson);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_supported_hf_families_json", ExactSpelling = true)]
        internal static extern uint synop_translate_supported_hf_families_json(IntPtr* outJson);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_ingest_hf_config", ExactSpelling = true)]
        internal static extern uint synop_translate_ingest_hf_config(
            byte* configJson,
            byte* modelNameOpt,
            IntPtr* outIrJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_purify_and_verify", ExactSpelling = true)]
        internal static extern uint synop_translate_purify_and_verify(
            byte* irJson,
            IntPtr* outReportJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_transpile_ir", ExactSpelling = true)]
        internal static extern uint synop_translate_transpile_ir(
            byte* irJson,
            byte* targetDialect,
            IntPtr* outReceiptJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_transpile_hf_config", ExactSpelling = true)]
        internal static extern uint synop_translate_transpile_hf_config(
            byte* configJson,
            byte* targetDialect,
            byte* modelNameOpt,
            IntPtr* outReceiptJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_weave_all", ExactSpelling = true)]
        internal static extern uint synop_translate_weave_all(
            byte* irJson,
            IntPtr* outWovenJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_build_weight_plan", ExactSpelling = true)]
        internal static extern uint synop_translate_build_weight_plan(
            byte* irJson,
            byte* targetDialect,
            IntPtr* outPlanJson,
            IntPtr* outPythonScript
        );

        // ============================================================================
        // 2. Bidirectional Weight & Layout Transposition Kernels (7 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_transpose_2d_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_transpose_2d_f32(
            float* src,
            nuint rows,
            nuint cols,
            float* dst,
            nuint dstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_transpose_oihw_to_hwio_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_transpose_oihw_to_hwio_f32(
            float* src,
            nuint o,
            nuint i,
            nuint kh,
            nuint kw,
            float* dst,
            nuint dstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_transpose_hwio_to_oihw_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_transpose_hwio_to_oihw_f32(
            float* src,
            nuint kh,
            nuint kw,
            nuint i,
            nuint o,
            float* dst,
            nuint dstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_split_fused_qkv_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_split_fused_qkv_f32(
            float* src,
            nuint qDim,
            nuint kDim,
            nuint vDim,
            nuint inDim,
            float* outQ,
            float* outK,
            float* outV
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_fuse_qkv_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_fuse_qkv_f32(
            float* q,
            float* k,
            float* v,
            nuint qDim,
            nuint kDim,
            nuint vDim,
            nuint inDim,
            float* dst,
            nuint dstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_rope_interleaved_to_half_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_rope_interleaved_to_half_f32(
            float* src,
            nuint numHeads,
            nuint headDim,
            nuint inDim,
            float* dst,
            nuint dstLen
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_rope_half_to_interleaved_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_rope_half_to_interleaved_f32(
            float* src,
            nuint numHeads,
            nuint headDim,
            nuint inDim,
            float* dst,
            nuint dstLen
        );

        // ============================================================================
        // 3. Live Numerical Equivalence Oracle & Hub Certification (2 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_verify_equivalence_f32", ExactSpelling = true)]
        internal static extern uint synop_translate_verify_equivalence_f32(
            float* sourceOut,
            float* targetOut,
            nuint len,
            double rtol,
            double atol,
            SynopEquivalenceReport* outReport
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_certify_model_hub", ExactSpelling = true)]
        internal static extern uint synop_translate_certify_model_hub(
            byte* irJson,
            nuint* batchDims,
            nuint dimsLen,
            ulong seed,
            SynopHubCertSummary* outSummary,
            IntPtr* outJsonOpt
        );

        // ============================================================================
        // 4. Hub RewriteRegistry Symbol & Kwarg Routing (3 symbols)
        // ============================================================================

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_list_rewrite_ops_json", ExactSpelling = true)]
        internal static extern uint synop_translate_list_rewrite_ops_json(IntPtr* outJson);

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_symbol_through_hub_json", ExactSpelling = true)]
        internal static extern uint synop_translate_symbol_through_hub_json(
            byte* sourceDialect,
            byte* symbol,
            byte* targetDialect,
            IntPtr* outRuleJson
        );

        [DllImport(SynopNativeLib.LibName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "synop_translate_kwarg_through_hub_json", ExactSpelling = true)]
        internal static extern uint synop_translate_kwarg_through_hub_json(
            byte* sourceDialect,
            byte* canonicalOp,
            byte* kwarg,
            byte* targetDialect,
            IntPtr* outProjJson
        );
    }
}
