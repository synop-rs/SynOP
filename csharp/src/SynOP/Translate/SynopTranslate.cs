using System;
using System.Runtime.InteropServices;
using System.Text;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Translate
{
    // ========================================================================
    // 1. Managed Value Result DTOs for `synop-translate`
    // ========================================================================

    /// <summary>Managed snapshot of `SynopEquivalenceReport` (48-byte C99 POD).</summary>
    public readonly struct EquivalenceReport
    {
        public readonly bool Passed;
        public readonly ulong NumElements;
        public readonly ulong NonFiniteCount;
        public readonly double MaxAbsErr;
        public readonly double MaxRelErr;
        public readonly double CosineSimilarity;

        internal EquivalenceReport(SynopEquivalenceReport raw)
        {
            Passed = raw.Passed != 0u;
            NumElements = raw.NumElements;
            NonFiniteCount = raw.NonFiniteCount;
            MaxAbsErr = raw.MaxAbsErr;
            MaxRelErr = raw.MaxRelErr;
            CosineSimilarity = raw.CosineSimilarity;
        }
    }

    /// <summary>Managed result of `SynopTranslationHub.CertifyModelHub` (32-byte POD summary + optional RFC 8259 JSON).</summary>
    public readonly struct HubCertResult
    {
        public readonly bool Certified;
        public readonly bool AllFinite;
        public readonly bool GradCheckPassed;
        public readonly bool NormHasCritical;
        public readonly ulong DimsTestedCount;
        public readonly double GradMaxRelErr;
        public readonly string? ReportJson;

        internal HubCertResult(SynopHubCertSummary raw, string? reportJson)
        {
            Certified = raw.Certified != 0u;
            AllFinite = raw.AllFinite != 0u;
            GradCheckPassed = raw.GradCheckPassed != 0u;
            NormHasCritical = raw.NormHasCritical != 0u;
            DimsTestedCount = raw.DimsTestedCount;
            GradMaxRelErr = raw.GradMaxRelErr;
            ReportJson = reportJson;
        }
    }

    /// <summary>Target-dialect weight remapping plan JSON and standalone Python safetensors remapper script.</summary>
    public readonly struct WeightPlanResult
    {
        public readonly string PlanJson;
        public readonly string PythonScript;

        internal WeightPlanResult(string planJson, string pythonScript)
        {
            PlanJson = planJson;
            PythonScript = pythonScript;
        }
    }

    /// <summary>Unfused Q, K, and V projection matrices produced by `SynopTranslationHub.SplitFusedQkvF32`.</summary>
    public readonly struct SplitQkvResult
    {
        public readonly float[] Q;
        public readonly float[] K;
        public readonly float[] V;

        internal SplitQkvResult(float[] q, float[] k, float[] v)
        {
            Q = q;
            K = k;
            V = v;
        }
    }

    // ========================================================================
    // 2. Managed Facade Wrapping All 20 Pure C99 `synop-translate` Symbols
    // ========================================================================

    /// <summary>
    /// Managed C# 9.0 / `netstandard2.1` + Unity IL2CPP AOT + .NET 8+ facade over the SynOP Central Hub
    /// translation, purification, weight transposition, numerical equivalence, certification, and rewrite registry API.
    /// </summary>
    public static class SynopTranslationHub
    {
        // --------------------------------------------------------------------
        // Safe UTF-8 Native Marshaling Helpers (Guaranteed `synop_string_free`)
        // --------------------------------------------------------------------

        private static string TakeOwnedUtf8String(IntPtr ptr)
        {
            if (ptr == IntPtr.Zero)
            {
                return string.Empty;
            }
            try
            {
                return Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
            }
            finally
            {
                NativeMethodsTranslate.synop_string_free(ptr);
            }
        }

        private static byte[] EncodeUtf8NullTerminated(string value)
        {
            int byteCount = Encoding.UTF8.GetByteCount(value);
            byte[] buf = new byte[byteCount + 1];
            if (byteCount > 0)
            {
                Encoding.UTF8.GetBytes(value, 0, value.Length, buf, 0);
            }
            buf[byteCount] = 0;
            return buf;
        }

        private static bool TryCheckedProduct(out int result, int a, int b)
        {
            if (a < 0 || b < 0)
            {
                result = 0;
                return false;
            }
            long prod = (long)a * b;
            if (prod > int.MaxValue)
            {
                result = 0;
                return false;
            }
            result = (int)prod;
            return true;
        }

        private static bool TryCheckedProduct3(out int result, int a, int b, int c)
        {
            if (!TryCheckedProduct(out int ab, a, b))
            {
                result = 0;
                return false;
            }
            return TryCheckedProduct(out result, ab, c);
        }

        private static bool TryCheckedProduct4(out int result, int a, int b, int c, int d)
        {
            if (!TryCheckedProduct(out int ab, a, b) || !TryCheckedProduct(out int cd, c, d))
            {
                result = 0;
                return false;
            }
            return TryCheckedProduct(out result, ab, cd);
        }

        // --------------------------------------------------------------------
        // 1. Catalogs & Central Hub Canonical IR Transpilation (8 symbols)
        // --------------------------------------------------------------------

        /// <summary>1. Returns a JSON array of all 7 supported target framework dialect identifiers.</summary>
        public static unsafe SynopResult<string> SupportedDialectsJson()
        {
            IntPtr rawPtr = IntPtr.Zero;
            uint st = NativeMethodsTranslate.synop_translate_supported_dialects_json(&rawPtr);
            if (st != 0u)
            {
                if (rawPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(rawPtr);
                }
                return SynopResult<string>.FromLastError(st);
            }
            return SynopResult<string>.Ok(TakeOwnedUtf8String(rawPtr));
        }

        /// <summary>2. Returns a JSON array of all supported HuggingFace architecture family identifiers.</summary>
        public static unsafe SynopResult<string> SupportedHfFamiliesJson()
        {
            IntPtr rawPtr = IntPtr.Zero;
            uint st = NativeMethodsTranslate.synop_translate_supported_hf_families_json(&rawPtr);
            if (st != 0u)
            {
                if (rawPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(rawPtr);
                }
                return SynopResult<string>.FromLastError(st);
            }
            return SynopResult<string>.Ok(TakeOwnedUtf8String(rawPtr));
        }

        /// <summary>3. Ingests a HuggingFace `config.json` string into a canonical `SynopCanonicalModel` JSON.</summary>
        public static unsafe SynopResult<string> IngestHfConfig(string configJson, string? modelName = null)
        {
            if (configJson == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "configJson is null");
            }

            byte[] cfgBuf = EncodeUtf8NullTerminated(configJson);
            byte[]? nameBuf = modelName != null ? EncodeUtf8NullTerminated(modelName) : null;
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pCfg = cfgBuf)
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_ingest_hf_config(pCfg, pName, &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>4. Purifies in-place ops / stateful RNG and verifies a canonical IR JSON.</summary>
        public static unsafe SynopResult<string> PurifyAndVerify(string irJson)
        {
            if (irJson == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "irJson is null");
            }

            byte[] irBuf = EncodeUtf8NullTerminated(irJson);
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pIr = irBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_purify_and_verify(pIr, &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>5. Purifies, verifies, builds a weight plan, and emits target dialect code from canonical IR JSON.</summary>
        public static unsafe SynopResult<string> TranspileIr(string irJson, string targetDialect)
        {
            if (irJson == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "irJson is null");
            }
            if (targetDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "targetDialect is null");
            }

            byte[] irBuf = EncodeUtf8NullTerminated(irJson);
            byte[] dialectBuf = EncodeUtf8NullTerminated(targetDialect);
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pIr = irBuf)
            fixed (byte* pDialect = dialectBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_transpile_ir(pIr, pDialect, &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>6. End-to-end HuggingFace `config.json` -> SynOP Central Hub -> target dialect transpilation.</summary>
        public static unsafe SynopResult<string> TranspileHfConfig(
            string configJson,
            string targetDialect,
            string? modelName = null)
        {
            if (configJson == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "configJson is null");
            }
            if (targetDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "targetDialect is null");
            }

            byte[] cfgBuf = EncodeUtf8NullTerminated(configJson);
            byte[] dialectBuf = EncodeUtf8NullTerminated(targetDialect);
            byte[]? nameBuf = modelName != null ? EncodeUtf8NullTerminated(modelName) : null;
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pCfg = cfgBuf)
            fixed (byte* pDialect = dialectBuf)
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_transpile_hf_config(
                    pCfg,
                    pDialect,
                    pName,
                    &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>7. Purifies &amp; verifies canonical IR once at the SynOP hub and weaves it to ALL 7 target dialects.</summary>
        public static unsafe SynopResult<string> WeaveAll(string irJson)
        {
            if (irJson == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "irJson is null");
            }

            byte[] irBuf = EncodeUtf8NullTerminated(irJson);
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pIr = irBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_weave_all(pIr, &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>8. Builds a target dialect `WeightRemapPlan` JSON and standalone Python safetensors remapping script.</summary>
        public static unsafe SynopResult<WeightPlanResult> BuildWeightPlan(string irJson, string targetDialect)
        {
            if (irJson == null)
            {
                return SynopResult<WeightPlanResult>.Err(SynopStatus.ErrNullPointer, "irJson is null");
            }
            if (targetDialect == null)
            {
                return SynopResult<WeightPlanResult>.Err(SynopStatus.ErrNullPointer, "targetDialect is null");
            }

            byte[] irBuf = EncodeUtf8NullTerminated(irJson);
            byte[] dialectBuf = EncodeUtf8NullTerminated(targetDialect);
            IntPtr planPtr = IntPtr.Zero;
            IntPtr scriptPtr = IntPtr.Zero;

            try
            {
                uint st;
                fixed (byte* pIr = irBuf)
                fixed (byte* pDialect = dialectBuf)
                {
                    st = NativeMethodsTranslate.synop_translate_build_weight_plan(
                        pIr,
                        pDialect,
                        &planPtr,
                        &scriptPtr);
                }

                if (st != 0u)
                {
                    return SynopResult<WeightPlanResult>.FromLastError(st);
                }

                string planJson = planPtr != IntPtr.Zero
                    ? (Marshal.PtrToStringUTF8(planPtr) ?? string.Empty)
                    : string.Empty;
                string pythonScript = scriptPtr != IntPtr.Zero
                    ? (Marshal.PtrToStringUTF8(scriptPtr) ?? string.Empty)
                    : string.Empty;
                return SynopResult<WeightPlanResult>.Ok(new WeightPlanResult(planJson, pythonScript));
            }
            finally
            {
                if (planPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(planPtr);
                }
                if (scriptPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(scriptPtr);
                }
            }
        }

        // --------------------------------------------------------------------
        // 2. Bidirectional Weight & Layout Transposition Kernels (7 symbols)
        // --------------------------------------------------------------------

        /// <summary>9. Exact 2D transpose `[rows, cols] -&gt; [cols, rows]` (PyTorch OutIn &lt;-&gt; Flax InOut).</summary>
        public static unsafe SynopResult<float[]> Transpose2dF32(ReadOnlySpan<float> src, int rows, int cols)
        {
            if (!TryCheckedProduct(out int total, rows, cols))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing 2D shape");
            }
            if (src.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match rows * cols");
            }

            float[] dst = new float[total];
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_transpose_2d_f32(
                    pSrc,
                    (nuint)rows,
                    (nuint)cols,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        /// <summary>10. Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -&gt; [kH, kW, I, O]`.</summary>
        public static unsafe SynopResult<float[]> TransposeOihwToHwioF32(
            ReadOnlySpan<float> src,
            int o,
            int i,
            int kh,
            int kw)
        {
            if (!TryCheckedProduct4(out int total, o, i, kh, kw))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing OIHW shape");
            }
            if (src.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match o * i * kh * kw");
            }

            float[] dst = new float[total];
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_transpose_oihw_to_hwio_f32(
                    pSrc,
                    (nuint)o,
                    (nuint)i,
                    (nuint)kh,
                    (nuint)kw,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        /// <summary>11. Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -&gt; [O, I, kH, kW]`.</summary>
        public static unsafe SynopResult<float[]> TransposeHwioToOihwF32(
            ReadOnlySpan<float> src,
            int kh,
            int kw,
            int i,
            int o)
        {
            if (!TryCheckedProduct4(out int total, kh, kw, i, o))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing HWIO shape");
            }
            if (src.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match kh * kw * i * o");
            }

            float[] dst = new float[total];
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_transpose_hwio_to_oihw_f32(
                    pSrc,
                    (nuint)kh,
                    (nuint)kw,
                    (nuint)i,
                    (nuint)o,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        /// <summary>12. Splits a fused QKV projection `[qDim + kDim + vDim, inDim]` into `(Q, K, V)`.</summary>
        public static unsafe SynopResult<SplitQkvResult> SplitFusedQkvF32(
            ReadOnlySpan<float> src,
            int qDim,
            int kDim,
            int vDim,
            int inDim)
        {
            if (!TryCheckedProduct(out int qLen, qDim, inDim)
                || !TryCheckedProduct(out int kLen, kDim, inDim)
                || !TryCheckedProduct(out int vLen, vDim, inDim))
            {
                return SynopResult<SplitQkvResult>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing QKV shape");
            }

            long totalLong = (long)qLen + kLen + vLen;
            if (totalLong > int.MaxValue || src.Length != (int)totalLong)
            {
                return SynopResult<SplitQkvResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match (qDim + kDim + vDim) * inDim");
            }

            float[] q = new float[qLen];
            float[] k = new float[kLen];
            float[] v = new float[vLen];

            fixed (float* pSrc = src)
            fixed (float* pQ = q)
            fixed (float* pK = k)
            fixed (float* pV = v)
            {
                uint st = NativeMethodsTranslate.synop_translate_split_fused_qkv_f32(
                    pSrc,
                    (nuint)qDim,
                    (nuint)kDim,
                    (nuint)vDim,
                    (nuint)inDim,
                    pQ,
                    pK,
                    pV);
                return st == 0u
                    ? SynopResult<SplitQkvResult>.Ok(new SplitQkvResult(q, k, v))
                    : SynopResult<SplitQkvResult>.FromLastError(st);
            }
        }

        /// <summary>13. Fuses separate `(q, k, v)` projections into `[qDim + kDim + vDim, inDim]`.</summary>
        public static unsafe SynopResult<float[]> FuseQkvF32(
            ReadOnlySpan<float> q,
            ReadOnlySpan<float> k,
            ReadOnlySpan<float> v,
            int qDim,
            int kDim,
            int vDim,
            int inDim)
        {
            if (!TryCheckedProduct(out int qLen, qDim, inDim)
                || !TryCheckedProduct(out int kLen, kDim, inDim)
                || !TryCheckedProduct(out int vLen, vDim, inDim))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing QKV shape");
            }

            long totalLong = (long)qLen + kLen + vLen;
            if (totalLong > int.MaxValue)
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "fused QKV length overflows Int32");
            }
            if (q.Length != qLen || k.Length != kLen || v.Length != vLen)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "q, k, or v length does not match expected QKV dimensions");
            }

            float[] dst = new float[(int)totalLong];
            fixed (float* pQ = q)
            fixed (float* pK = k)
            fixed (float* pV = v)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_fuse_qkv_f32(
                    pQ,
                    pK,
                    pV,
                    (nuint)qDim,
                    (nuint)kDim,
                    (nuint)vDim,
                    (nuint)inDim,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        /// <summary>14. Permutes Q/K projection rows from interleaved RoPE layout to split-half RoPE layout.</summary>
        public static unsafe SynopResult<float[]> RopeInterleavedToHalfF32(
            ReadOnlySpan<float> src,
            int numHeads,
            int headDim,
            int inDim)
        {
            if (!TryCheckedProduct3(out int total, numHeads, headDim, inDim))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing RoPE shape");
            }
            if (src.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match numHeads * headDim * inDim");
            }

            float[] dst = new float[total];
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_rope_interleaved_to_half_f32(
                    pSrc,
                    (nuint)numHeads,
                    (nuint)headDim,
                    (nuint)inDim,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        /// <summary>15. Permutes Q/K projection rows from split-half RoPE layout to interleaved RoPE layout.</summary>
        public static unsafe SynopResult<float[]> RopeHalfToInterleavedF32(
            ReadOnlySpan<float> src,
            int numHeads,
            int headDim,
            int inDim)
        {
            if (!TryCheckedProduct3(out int total, numHeads, headDim, inDim))
            {
                return SynopResult<float[]>.Err(SynopStatus.ErrInvalidArg, "invalid or overflowing RoPE shape");
            }
            if (src.Length != total)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "src length does not match numHeads * headDim * inDim");
            }

            float[] dst = new float[total];
            fixed (float* pSrc = src)
            fixed (float* pDst = dst)
            {
                uint st = NativeMethodsTranslate.synop_translate_rope_half_to_interleaved_f32(
                    pSrc,
                    (nuint)numHeads,
                    (nuint)headDim,
                    (nuint)inDim,
                    pDst,
                    (nuint)dst.Length);
                return st == 0u
                    ? SynopResult<float[]>.Ok(dst)
                    : SynopResult<float[]>.FromLastError(st);
            }
        }

        // --------------------------------------------------------------------
        // 3. Live Numerical Equivalence Oracle & Hub Certification (2 symbols)
        // --------------------------------------------------------------------

        /// <summary>16. Verifies numerical equivalence between `sourceOut` and `targetOut` elementwise and by cosine similarity.</summary>
        public static unsafe SynopResult<EquivalenceReport> VerifyEquivalenceF32(
            ReadOnlySpan<float> sourceOut,
            ReadOnlySpan<float> targetOut,
            double rtol = 1e-4,
            double atol = 1e-5)
        {
            if (sourceOut.Length != targetOut.Length)
            {
                return SynopResult<EquivalenceReport>.Err(
                    SynopStatus.ErrInvalidArg,
                    "sourceOut and targetOut lengths must match");
            }

            SynopEquivalenceReport raw = default;
            fixed (float* pSrc = sourceOut)
            fixed (float* pTgt = targetOut)
            {
                uint st = NativeMethodsTranslate.synop_translate_verify_equivalence_f32(
                    pSrc,
                    pTgt,
                    (nuint)sourceOut.Length,
                    rtol,
                    atol,
                    &raw);
                return st == 0u
                    ? SynopResult<EquivalenceReport>.Ok(new EquivalenceReport(raw))
                    : SynopResult<EquivalenceReport>.FromLastError(st);
            }
        }

        /// <summary>17. Certifies a canonical model JSON across `batchDims` with `NormChecker` &amp; `GradientChecker`.</summary>
        public static unsafe SynopResult<HubCertResult> CertifyModelHub(
            string irJson,
            ReadOnlySpan<int> batchDims,
            ulong seed = 42UL,
            bool includeJson = true)
        {
            if (irJson == null)
            {
                return SynopResult<HubCertResult>.Err(SynopStatus.ErrNullPointer, "irJson is null");
            }

            Span<nuint> nativeDims = batchDims.Length <= 32
                ? stackalloc nuint[batchDims.Length]
                : new nuint[batchDims.Length];
            for (int idx = 0; idx < batchDims.Length; idx++)
            {
                if (batchDims[idx] < 0)
                {
                    return SynopResult<HubCertResult>.Err(
                        SynopStatus.ErrInvalidArg,
                        "batchDims entries must be non-negative");
                }
                nativeDims[idx] = (nuint)batchDims[idx];
            }

            byte[] irBuf = EncodeUtf8NullTerminated(irJson);
            SynopHubCertSummary summary = default;
            IntPtr jsonPtr = IntPtr.Zero;

            try
            {
                uint st;
                fixed (byte* pIr = irBuf)
                fixed (nuint* pDims = nativeDims)
                {
                    st = NativeMethodsTranslate.synop_translate_certify_model_hub(
                        pIr,
                        pDims,
                        (nuint)nativeDims.Length,
                        seed,
                        &summary,
                        includeJson ? &jsonPtr : null);
                }

                if (st != 0u)
                {
                    return SynopResult<HubCertResult>.FromLastError(st);
                }

                string? reportJson = includeJson
                    ? (jsonPtr != IntPtr.Zero ? (Marshal.PtrToStringUTF8(jsonPtr) ?? string.Empty) : string.Empty)
                    : null;
                return SynopResult<HubCertResult>.Ok(new HubCertResult(summary, reportJson));
            }
            finally
            {
                if (jsonPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(jsonPtr);
                }
            }
        }

        // --------------------------------------------------------------------
        // 4. Hub RewriteRegistry Symbol & Kwarg Routing (3 symbols)
        // --------------------------------------------------------------------

        /// <summary>18. Lists all canonical hub rewrite op keys registered in `RewriteRegistry` as a JSON array.</summary>
        public static unsafe SynopResult<string> ListRewriteOpsJson()
        {
            IntPtr rawPtr = IntPtr.Zero;
            uint st = NativeMethodsTranslate.synop_translate_list_rewrite_ops_json(&rawPtr);
            if (st != 0u)
            {
                if (rawPtr != IntPtr.Zero)
                {
                    NativeMethodsTranslate.synop_string_free(rawPtr);
                }
                return SynopResult<string>.FromLastError(st);
            }
            return SynopResult<string>.Ok(TakeOwnedUtf8String(rawPtr));
        }

        /// <summary>19. Translates a source framework symbol through the SynOP hub to a target dialect rewrite rule JSON.</summary>
        public static unsafe SynopResult<string> TranslateSymbolThroughHubJson(
            string sourceDialect,
            string symbol,
            string targetDialect)
        {
            if (sourceDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "sourceDialect is null");
            }
            if (symbol == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "symbol is null");
            }
            if (targetDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "targetDialect is null");
            }

            byte[] srcBuf = EncodeUtf8NullTerminated(sourceDialect);
            byte[] symBuf = EncodeUtf8NullTerminated(symbol);
            byte[] tgtBuf = EncodeUtf8NullTerminated(targetDialect);
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pSrc = srcBuf)
            fixed (byte* pSym = symBuf)
            fixed (byte* pTgt = tgtBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_symbol_through_hub_json(
                    pSrc,
                    pSym,
                    pTgt,
                    &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }

        /// <summary>20. Projects a keyword argument through the SynOP hub (`source_kw -&gt; canonical_kw -&gt; target_kw`) as JSON.</summary>
        public static unsafe SynopResult<string> TranslateKwargThroughHubJson(
            string sourceDialect,
            string canonicalOp,
            string kwarg,
            string targetDialect)
        {
            if (sourceDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "sourceDialect is null");
            }
            if (canonicalOp == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "canonicalOp is null");
            }
            if (kwarg == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "kwarg is null");
            }
            if (targetDialect == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "targetDialect is null");
            }

            byte[] srcBuf = EncodeUtf8NullTerminated(sourceDialect);
            byte[] opBuf = EncodeUtf8NullTerminated(canonicalOp);
            byte[] kwBuf = EncodeUtf8NullTerminated(kwarg);
            byte[] tgtBuf = EncodeUtf8NullTerminated(targetDialect);
            IntPtr outPtr = IntPtr.Zero;

            fixed (byte* pSrc = srcBuf)
            fixed (byte* pOp = opBuf)
            fixed (byte* pKw = kwBuf)
            fixed (byte* pTgt = tgtBuf)
            {
                uint st = NativeMethodsTranslate.synop_translate_kwarg_through_hub_json(
                    pSrc,
                    pOp,
                    pKw,
                    pTgt,
                    &outPtr);
                if (st != 0u)
                {
                    if (outPtr != IntPtr.Zero)
                    {
                        NativeMethodsTranslate.synop_string_free(outPtr);
                    }
                    return SynopResult<string>.FromLastError(st);
                }
            }

            return SynopResult<string>.Ok(TakeOwnedUtf8String(outPtr));
        }
    }
}
