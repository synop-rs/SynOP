using System;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Graph
{
    /// <summary>Managed summary of `SynopPassReport` (24-byte C99 POD).</summary>
    public readonly struct PassReport
    {
        public readonly uint OrigLiveOps;
        public readonly uint DceRemoved;
        public readonly uint CseDeduped;
        public readonly uint FusedAddRmsnorm;
        public readonly uint FusedBiasAct;
        public readonly uint OptLiveOps;

        internal PassReport(SynopPassReportNative raw)
        {
            OrigLiveOps = raw.OrigLiveOps;
            DceRemoved = raw.DceRemoved;
            CseDeduped = raw.CseDeduped;
            FusedAddRmsnorm = raw.FusedAddRmsnorm;
            FusedBiasAct = raw.FusedBiasAct;
            OptLiveOps = raw.OptLiveOps;
        }
    }

    /// <summary>Managed summary of `SynopGeneralFusionReport` (20-byte C99 POD).</summary>
    public readonly struct GeneralFusionReport
    {
        public readonly uint RegionsCreated;
        public readonly uint NodesAbsorbed;
        public readonly uint ElementwiseRegions;
        public readonly uint RmsnormFusedRegions;
        public readonly uint FmaRewrites;

        internal GeneralFusionReport(SynopGeneralFusionReportNative raw)
        {
            RegionsCreated = raw.RegionsCreated;
            NodesAbsorbed = raw.NodesAbsorbed;
            ElementwiseRegions = raw.ElementwiseRegions;
            RmsnormFusedRegions = raw.RmsnormFusedRegions;
            FmaRewrites = raw.FmaRewrites;
        }
    }

    /// <summary>Fusion pass counters returned by `IrGraph.FusionPass`.</summary>
    public readonly struct FusionPassCounts
    {
        public readonly uint FusedAddRmsnorm;
        public readonly uint FusedBiasAct;

        public FusionPassCounts(uint fusedAddRmsnorm, uint fusedBiasAct)
        {
            FusedAddRmsnorm = fusedAddRmsnorm;
            FusedBiasAct = fusedBiasAct;
        }
    }

    /// <summary>Managed symbolic variable binding matching `SynopSymBinding` (16-byte C99 POD).</summary>
    public readonly struct SymBinding
    {
        public readonly uint VarId;
        public readonly long Value;

        public SymBinding(uint varId, long value)
        {
            VarId = varId;
            Value = value;
        }

        internal SynopSymBindingNative ToNative()
        {
            return new SynopSymBindingNative
            {
                VarId = VarId,
                Pad0 = 0u,
                Value = Value,
            };
        }
    }

    /// <summary>Managed symbolic bounds matching `SynopSymBounds` (16-byte C99 POD).</summary>
    public readonly struct SymBounds
    {
        public readonly long MinVal;
        public readonly long MaxVal;

        internal SymBounds(SynopSymBoundsNative raw)
        {
            MinVal = raw.MinVal;
            MaxVal = raw.MaxVal;
        }
    }

    /// <summary>Managed summary of `SynopGraphCompilerCatalog` (128-byte C99 POD).</summary>
    public readonly struct GraphCompilerCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint CachedCpuJitKernels;
        public readonly uint CodegenTargetCount;
        public readonly uint AttentionMaskCount;
        public readonly uint JitTierCount;
        public readonly bool HostSupportsNativeJit;
        public readonly bool CudaSupportsGraphCapture;
        public readonly string CpuBackendName;
        public readonly string CudaBackendName;

        internal unsafe GraphCompilerCatalog(SynopGraphCompilerCatalogNative* raw)
        {
            PubUseSymbolCount = raw->PubUseSymbolCount;
            CachedCpuJitKernels = raw->CachedCpuJitKernels;
            CodegenTargetCount = raw->CodegenTargetCount;
            AttentionMaskCount = raw->AttentionMaskCount;
            JitTierCount = raw->JitTierCount;
            HostSupportsNativeJit = raw->HostSupportsNativeJit != 0;
            CudaSupportsGraphCapture = raw->CudaSupportsGraphCapture != 0;
            CpuBackendName = NativeMethodsFoundation.DecodeFixedUtf8(raw->CpuBackendName, 48);
            CudaBackendName = NativeMethodsFoundation.DecodeFixedUtf8(raw->CudaBackendName, 56);
        }
    }

    // ============================================================================
    // 1. IrGraph
    // ============================================================================

    public sealed class IrGraph : IDisposable
    {
        private IntPtr _handle;

        internal IrGraph(IntPtr rawHandle)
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

        ~IrGraph()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_ir_graph_free(h);
            }
        }

        public unsafe SynopResult<uint> NumNodes()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_num_nodes(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> NumValues()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_num_values(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> LiveComputeOps()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_live_compute_ops(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> VerifyAliasHazardFree()
        {
            byte ok = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_verify_alias_hazard_free(_handle, &ok);
            return st == 0u ? SynopResult<bool>.Ok(ok != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<PassReport> Optimize()
        {
            SynopPassReportNative raw = default;
            uint st = NativeMethodsGraph.synop_ir_graph_optimize(_handle, &raw);
            return st == 0u
                ? SynopResult<PassReport>.Ok(new PassReport(raw))
                : SynopResult<PassReport>.FromLastError(st);
        }

        public unsafe SynopResult<uint> CsePass()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_cse_pass(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> DcePass()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_dce_pass(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<FusionPassCounts> FusionPass()
        {
            uint fusedAddRmsnorm = 0;
            uint fusedBiasAct = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_fusion_pass(
                _handle, &fusedAddRmsnorm, &fusedBiasAct
            );
            return st == 0u
                ? SynopResult<FusionPassCounts>.Ok(new FusionPassCounts(fusedAddRmsnorm, fusedBiasAct))
                : SynopResult<FusionPassCounts>.FromLastError(st);
        }

        public unsafe SynopResult<GeneralFusionReport> GeneralFusionPass()
        {
            SynopGeneralFusionReportNative raw = default;
            uint st = NativeMethodsGraph.synop_ir_graph_general_fusion_pass(_handle, &raw);
            return st == 0u
                ? SynopResult<GeneralFusionReport>.Ok(new GeneralFusionReport(raw))
                : SynopResult<GeneralFusionReport>.FromLastError(st);
        }

        public unsafe SynopResult<byte[]> SaveAotBytes()
        {
            nuint len = 0;
            uint st = NativeMethodsGraph.synop_ir_graph_save_aot_bytes(_handle, null, 0, &len);
            if (st != 0u) return SynopResult<byte[]>.FromLastError(st);

            int count = checked((int)len);
            byte[] buf = count > 0 ? new byte[count] : Array.Empty<byte>();
            if (count > 0)
            {
                fixed (byte* pBuf = buf)
                {
                    st = NativeMethodsGraph.synop_ir_graph_save_aot_bytes(_handle, pBuf, (nuint)count, &len);
                    if (st != 0u) return SynopResult<byte[]>.FromLastError(st);
                }
                if ((int)len != count)
                {
                    Array.Resize(ref buf, checked((int)len));
                }
            }
            return SynopResult<byte[]>.Ok(buf);
        }

        public static unsafe SynopResult<IrGraph> LoadAotBytes(ReadOnlySpan<byte> rawBytes)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pRaw = rawBytes)
            {
                uint st = NativeMethodsGraph.synop_ir_graph_load_aot_bytes(pRaw, (nuint)rawBytes.Length, &raw);
                return st == 0u
                    ? SynopResult<IrGraph>.Ok(new IrGraph(raw))
                    : SynopResult<IrGraph>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 2. GraphBuilder
    // ============================================================================

    public sealed class GraphBuilder : IDisposable
    {
        private IntPtr _handle;

        internal GraphBuilder(IntPtr rawHandle)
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

        ~GraphBuilder()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_graph_builder_free(h);
            }
        }

        public static unsafe SynopResult<GraphBuilder> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_builder_new(&raw);
            return st == 0u
                ? SynopResult<GraphBuilder>.Ok(new GraphBuilder(raw))
                : SynopResult<GraphBuilder>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Input(ReadOnlySpan<long> dims, string? dtype = "f32")
        {
            bool hasDtype = dtype != null && dtype.Length > 0;
            int byteCount = hasDtype ? Encoding.UTF8.GetByteCount(dtype!) : 0;
            Span<byte> dtBuf = byteCount < 128 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            if (hasDtype)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(dtype!, dtBuf);
            }

            uint vid = 0;
            fixed (long* pDims = dims)
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsGraph.synop_graph_builder_input(
                    _handle,
                    pDims,
                    (nuint)dims.Length,
                    hasDtype ? pDt : null,
                    &vid
                );
                return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> Param(string name, Tensor tensor)
        {
            if (name == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "name is null");
            }
            if (tensor == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrNullPointer, "tensor is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            uint vid = 0;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsGraph.synop_graph_builder_param(
                    _handle, pName, tensor.RawHandle, &vid
                );
                return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> Add(uint a, uint b)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_add(_handle, a, b, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Sub(uint a, uint b)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_sub(_handle, a, b, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Mul(uint a, uint b)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_mul(_handle, a, b, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Scale(uint x, float factor)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_scale(_handle, x, factor, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> MatMul(uint a, uint b, bool transposeB = false)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_matmul(_handle, a, b, transposeB, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Activation(uint x, string? kind = "silu")
        {
            bool hasKind = kind != null && kind.Length > 0;
            int byteCount = hasKind ? Encoding.UTF8.GetByteCount(kind!) : 0;
            Span<byte> kBuf = byteCount < 64 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            if (hasKind)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(kind!, kBuf);
            }

            uint vid = 0;
            fixed (byte* pKind = kBuf)
            {
                uint st = NativeMethodsGraph.synop_graph_builder_activation(
                    _handle, x, hasKind ? pKind : null, &vid
                );
                return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> RmsNorm(uint x, uint weight, float eps = 1e-6f)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_rmsnorm(_handle, x, weight, eps, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> SwiGlu(uint gate, uint up)
        {
            uint vid = 0;
            uint st = NativeMethodsGraph.synop_graph_builder_swiglu(_handle, gate, up, &vid);
            return st == 0u ? SynopResult<uint>.Ok(vid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopUnitResult SetOutputs(ReadOnlySpan<uint> outputs)
        {
            fixed (uint* pOut = outputs)
            {
                uint st = NativeMethodsGraph.synop_graph_builder_set_outputs(
                    _handle, pOut, (nuint)outputs.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<IrGraph> Build()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_builder_build(_handle, &raw);
            return st == 0u
                ? SynopResult<IrGraph>.Ok(new IrGraph(raw))
                : SynopResult<IrGraph>.FromLastError(st);
        }
    }

    // ============================================================================
    // 3. GraphExecutor
    // ============================================================================

    public sealed class GraphExecutor : IDisposable
    {
        private IntPtr _handle;

        internal GraphExecutor(IntPtr rawHandle)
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

        ~GraphExecutor()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_graph_executor_free(h);
            }
        }

        public static unsafe SynopResult<GraphExecutor> Compile(
            IrGraph graph,
            bool optimize = true,
            bool jit = false)
        {
            if (graph == null)
            {
                return SynopResult<GraphExecutor>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_executor_compile(
                graph.RawHandle, optimize, jit, &raw
            );
            return st == 0u
                ? SynopResult<GraphExecutor>.Ok(new GraphExecutor(raw))
                : SynopResult<GraphExecutor>.FromLastError(st);
        }

        public unsafe SynopResult<uint> LiveKernelCount()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_graph_executor_live_kernel_count(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> JitKernelCount()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_graph_executor_jit_kernel_count(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopUnitResult SetInputF32(uint slot, ReadOnlySpan<float> data)
        {
            fixed (float* pData = data)
            {
                uint st = NativeMethodsGraph.synop_graph_executor_set_input_f32(
                    _handle, slot, pData, (nuint)data.Length
                );
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public SynopUnitResult Execute()
        {
            uint st = NativeMethodsGraph.synop_graph_executor_execute(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        /// <summary>Zero-GC copy into caller-supplied span (Unity frame-loop friendly).</summary>
        public unsafe SynopResult<nuint> CopyOutputF32To(uint outIdx, Span<float> destination)
        {
            nuint written = 0;
            fixed (float* pDst = destination)
            {
                uint st = NativeMethodsGraph.synop_graph_executor_read_output_f32(
                    _handle, outIdx, pDst, (nuint)destination.Length, &written
                );
                return st == 0u ? SynopResult<nuint>.Ok(written) : SynopResult<nuint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<float[]> ReadOutputF32(uint outIdx)
        {
            nuint len = 0;
            uint st = NativeMethodsGraph.synop_graph_executor_read_output_f32(
                _handle, outIdx, null, 0, &len
            );
            if (st != 0u) return SynopResult<float[]>.FromLastError(st);

            int count = checked((int)len);
            float[] buf = count > 0 ? new float[count] : Array.Empty<float>();
            if (count > 0)
            {
                fixed (float* pBuf = buf)
                {
                    st = NativeMethodsGraph.synop_graph_executor_read_output_f32(
                        _handle, outIdx, pBuf, (nuint)count, &len
                    );
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }
                if ((int)len != count)
                {
                    Array.Resize(ref buf, checked((int)len));
                }
            }
            return SynopResult<float[]>.Ok(buf);
        }

        public unsafe SynopResult<Tensor> OutputTensor(uint outIdx)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_executor_output_tensor(_handle, outIdx, &raw);
            return st == 0u
                ? SynopResult<Tensor>.Ok(new Tensor(raw))
                : SynopResult<Tensor>.FromLastError(st);
        }
    }

    // ============================================================================
    // 4. Dynamic GraphTracer
    // ============================================================================

    public sealed class GraphTracer : IDisposable
    {
        private IntPtr _handle;

        internal GraphTracer(IntPtr rawHandle)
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

        ~GraphTracer()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_graph_tracer_free(h);
            }
        }

        public static unsafe SynopResult<GraphTracer> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_tracer_new(&raw);
            return st == 0u
                ? SynopResult<GraphTracer>.Ok(new GraphTracer(raw))
                : SynopResult<GraphTracer>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Input(ReadOnlySpan<long> dims, string? dtype = "f32")
        {
            bool hasDtype = dtype != null && dtype.Length > 0;
            int byteCount = hasDtype ? Encoding.UTF8.GetByteCount(dtype!) : 0;
            Span<byte> dtBuf = byteCount < 128 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            if (hasDtype)
            {
                NativeMethodsFoundation.WriteUtf8NullTerminated(dtype!, dtBuf);
            }

            uint tid = 0;
            fixed (long* pDims = dims)
            fixed (byte* pDt = dtBuf)
            {
                uint st = NativeMethodsGraph.synop_graph_tracer_input(
                    _handle,
                    pDims,
                    (nuint)dims.Length,
                    hasDtype ? pDt : null,
                    &tid
                );
                return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
            }
        }

        public unsafe SynopResult<uint> Add(uint a, uint b)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_add(_handle, a, b, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Sub(uint a, uint b)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_sub(_handle, a, b, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Mul(uint a, uint b)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_mul(_handle, a, b, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Scale(uint x, float factor)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_scale(_handle, x, factor, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Relu(uint x)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_relu(_handle, x, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Gelu(uint x)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_gelu(_handle, x, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Silu(uint x)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_silu(_handle, x, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> MatMul(uint a, uint b, bool transposeB = false)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_matmul(_handle, a, b, transposeB, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<uint> SwiGlu(uint gate, uint up)
        {
            uint tid = 0;
            uint st = NativeMethodsGraph.synop_graph_tracer_swiglu(_handle, gate, up, &tid);
            return st == 0u ? SynopResult<uint>.Ok(tid) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<IrGraph> Finish(ReadOnlySpan<uint> outputs)
        {
            IntPtr raw = IntPtr.Zero;
            fixed (uint* pOut = outputs)
            {
                uint st = NativeMethodsGraph.synop_graph_tracer_finish(
                    _handle, pOut, (nuint)outputs.Length, &raw
                );
                return st == 0u
                    ? SynopResult<IrGraph>.Ok(new IrGraph(raw))
                    : SynopResult<IrGraph>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 5. Static Liveness MemoryPlan & PointsToAliasDb
    // ============================================================================

    public sealed class MemoryPlan : IDisposable
    {
        private IntPtr _handle;

        internal MemoryPlan(IntPtr rawHandle)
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

        ~MemoryPlan()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_memory_plan_free(h);
            }
        }

        public static unsafe SynopResult<MemoryPlan> FromGraph(IrGraph graph)
        {
            if (graph == null)
            {
                return SynopResult<MemoryPlan>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_memory_plan_from_graph(graph.RawHandle, &raw);
            return st == 0u
                ? SynopResult<MemoryPlan>.Ok(new MemoryPlan(raw))
                : SynopResult<MemoryPlan>.FromLastError(st);
        }

        public unsafe SynopResult<uint> SlotCount()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_memory_plan_slot_count(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> NaiveBytes()
        {
            ulong b = 0;
            uint st = NativeMethodsGraph.synop_memory_plan_naive_bytes(_handle, &b);
            return st == 0u ? SynopResult<ulong>.Ok(b) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> PlannedBytes()
        {
            ulong b = 0;
            uint st = NativeMethodsGraph.synop_memory_plan_planned_bytes(_handle, &b);
            return st == 0u ? SynopResult<ulong>.Ok(b) : SynopResult<ulong>.FromLastError(st);
        }
    }

    public sealed class PointsToAliasDb : IDisposable
    {
        private IntPtr _handle;

        internal PointsToAliasDb(IntPtr rawHandle)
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

        ~PointsToAliasDb()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_alias_db_free(h);
            }
        }

        public static unsafe SynopResult<PointsToAliasDb> Analyze(IrGraph graph, MemoryPlan plan)
        {
            if (graph == null)
            {
                return SynopResult<PointsToAliasDb>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }
            if (plan == null)
            {
                return SynopResult<PointsToAliasDb>.Err(SynopStatus.ErrNullPointer, "plan is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_alias_db_analyze(
                graph.RawHandle, plan.RawHandle, &raw
            );
            return st == 0u
                ? SynopResult<PointsToAliasDb>.Ok(new PointsToAliasDb(raw))
                : SynopResult<PointsToAliasDb>.FromLastError(st);
        }

        public unsafe SynopResult<bool> VerifyHazardFree()
        {
            byte ok = 0;
            uint st = NativeMethodsGraph.synop_alias_db_verify_hazard_free(_handle, &ok);
            return st == 0u ? SynopResult<bool>.Ok(ok != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<uint> HazardCount()
        {
            uint n = 0;
            uint st = NativeMethodsGraph.synop_alias_db_hazard_count(_handle, &n);
            return st == 0u ? SynopResult<uint>.Ok(n) : SynopResult<uint>.FromLastError(st);
        }
    }

    // ============================================================================
    // 6. 7-Layer SymbolicGuardCache & 4-Tier TieredJitEngine
    // ============================================================================

    public sealed class SymbolicGuardCache : IDisposable
    {
        private IntPtr _handle;

        internal SymbolicGuardCache(IntPtr rawHandle)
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

        ~SymbolicGuardCache()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_guard_cache_free(h);
            }
        }

        public static unsafe SynopResult<SymbolicGuardCache> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_guard_cache_new(&raw);
            return st == 0u
                ? SynopResult<SymbolicGuardCache>.Ok(new SymbolicGuardCache(raw))
                : SynopResult<SymbolicGuardCache>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> Hits()
        {
            ulong v = 0;
            uint st = NativeMethodsGraph.synop_guard_cache_hits(_handle, &v);
            return st == 0u ? SynopResult<ulong>.Ok(v) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> Misses()
        {
            ulong v = 0;
            uint st = NativeMethodsGraph.synop_guard_cache_misses(_handle, &v);
            return st == 0u ? SynopResult<ulong>.Ok(v) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<uint> Len()
        {
            uint v = 0;
            uint st = NativeMethodsGraph.synop_guard_cache_len(_handle, &v);
            return st == 0u ? SynopResult<uint>.Ok(v) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsEmpty()
        {
            byte v = 1;
            uint st = NativeMethodsGraph.synop_guard_cache_is_empty(_handle, &v);
            return st == 0u ? SynopResult<bool>.Ok(v != 0) : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<uint> InvalidatePrecisionEpoch(ulong oldEpoch)
        {
            uint evicted = 0;
            uint st = NativeMethodsGraph.synop_guard_cache_invalidate_precision_epoch(
                _handle, oldEpoch, &evicted
            );
            return st == 0u ? SynopResult<uint>.Ok(evicted) : SynopResult<uint>.FromLastError(st);
        }
    }

    public sealed class TieredJitEngine : IDisposable
    {
        private IntPtr _handle;

        internal TieredJitEngine(IntPtr rawHandle)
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

        ~TieredJitEngine()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_tiered_jit_free(h);
            }
        }

        public static unsafe SynopResult<TieredJitEngine> Create(
            IrGraph graph,
            ulong tier1Threshold = 2ul,
            ulong tier2Threshold = 8ul)
        {
            if (graph == null)
            {
                return SynopResult<TieredJitEngine>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_tiered_jit_new(
                graph.RawHandle, tier1Threshold, tier2Threshold, &raw
            );
            return st == 0u
                ? SynopResult<TieredJitEngine>.Ok(new TieredJitEngine(raw))
                : SynopResult<TieredJitEngine>.FromLastError(st);
        }

        public unsafe SynopResult<ulong> CallCount()
        {
            ulong v = 0;
            uint st = NativeMethodsGraph.synop_tiered_jit_call_count(_handle, &v);
            return st == 0u ? SynopResult<ulong>.Ok(v) : SynopResult<ulong>.FromLastError(st);
        }

        public unsafe SynopResult<uint> ArtifactCount()
        {
            uint v = 0;
            uint st = NativeMethodsGraph.synop_tiered_jit_artifact_count(_handle, &v);
            return st == 0u ? SynopResult<uint>.Ok(v) : SynopResult<uint>.FromLastError(st);
        }

        public unsafe SynopResult<float[]> RunF32(
            ReadOnlySpan<float[]> inputs,
            nuint expectedOutElems)
        {
            int numInputs = inputs.Length;
            GCHandle[] pinned = numInputs > 0 ? new GCHandle[numInputs] : Array.Empty<GCHandle>();
            IntPtr[] ptrs = numInputs > 0 ? new IntPtr[numInputs] : Array.Empty<IntPtr>();
            nuint[] lens = numInputs > 0 ? new nuint[numInputs] : Array.Empty<nuint>();
            int pinnedCount = 0;

            try
            {
                for (int i = 0; i < numInputs; i++)
                {
                    float[] arr = inputs[i];
                    if (arr == null)
                    {
                        return SynopResult<float[]>.Err(
                            SynopStatus.ErrNullPointer,
                            "inputs element is null"
                        );
                    }
                    pinned[i] = GCHandle.Alloc(arr, GCHandleType.Pinned);
                    pinnedCount++;
                    ptrs[i] = pinned[i].AddrOfPinnedObject();
                    lens[i] = (nuint)arr.Length;
                }

                int outCap = checked((int)expectedOutElems);
                float[] outBuf = outCap > 0 ? new float[outCap] : Array.Empty<float>();
                nuint written = 0;

                fixed (IntPtr* pPtrs = ptrs)
                fixed (nuint* pLens = lens)
                fixed (float* pOut = outBuf)
                {
                    uint st = NativeMethodsGraph.synop_tiered_jit_run_f32(
                        _handle,
                        numInputs > 0 ? (float**)pPtrs : null,
                        numInputs > 0 ? pLens : null,
                        (nuint)numInputs,
                        pOut,
                        (nuint)outCap,
                        &written
                    );
                    if (st != 0u) return SynopResult<float[]>.FromLastError(st);
                }

                if ((int)written != outCap)
                {
                    Array.Resize(ref outBuf, checked((int)written));
                }
                return SynopResult<float[]>.Ok(outBuf);
            }
            finally
            {
                for (int i = 0; i < pinnedCount; i++)
                {
                    if (pinned[i].IsAllocated)
                    {
                        pinned[i].Free();
                    }
                }
            }
        }
    }

    // ============================================================================
    // 7. Symbolic Shape Engine: SymExpr, SymVar & SymEngine
    // ============================================================================

    public sealed class SymExpr : IDisposable
    {
        private IntPtr _handle;

        internal SymExpr(IntPtr rawHandle)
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

        ~SymExpr()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_sym_expr_free(h);
            }
        }

        public static unsafe SynopResult<SymExpr> Constant(long value)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_sym_expr_constant(value, &raw);
            return st == 0u
                ? SynopResult<SymExpr>.Ok(new SymExpr(raw))
                : SynopResult<SymExpr>.FromLastError(st);
        }

        public unsafe SynopResult<SymExpr> Add(SymExpr other)
        {
            if (other == null)
            {
                return SynopResult<SymExpr>.Err(SynopStatus.ErrNullPointer, "other is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_sym_expr_add(_handle, other._handle, &raw);
            return st == 0u
                ? SynopResult<SymExpr>.Ok(new SymExpr(raw))
                : SynopResult<SymExpr>.FromLastError(st);
        }

        public unsafe SynopResult<SymExpr> Mul(SymExpr other)
        {
            if (other == null)
            {
                return SynopResult<SymExpr>.Err(SynopStatus.ErrNullPointer, "other is null");
            }
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_sym_expr_mul(_handle, other._handle, &raw);
            return st == 0u
                ? SynopResult<SymExpr>.Ok(new SymExpr(raw))
                : SynopResult<SymExpr>.FromLastError(st);
        }
    }

    public readonly struct SymVar : IDisposable
    {
        public readonly uint Id;
        public readonly SymExpr Expr;

        public SymVar(uint id, SymExpr expr)
        {
            Id = id;
            Expr = expr;
        }

        public void Dispose()
        {
            if (Expr != null)
            {
                Expr.Dispose();
            }
        }
    }

    public sealed class SymEngine : IDisposable
    {
        private IntPtr _handle;

        internal SymEngine(IntPtr rawHandle)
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

        ~SymEngine()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsGraph.synop_sym_engine_free(h);
            }
        }

        public static unsafe SynopResult<SymEngine> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_sym_engine_new(&raw);
            return st == 0u
                ? SynopResult<SymEngine>.Ok(new SymEngine(raw))
                : SynopResult<SymEngine>.FromLastError(st);
        }

        public unsafe SynopResult<SymVar> NewVar(string name, long minVal, long maxVal)
        {
            if (name == null)
            {
                return SynopResult<SymVar>.Err(SynopStatus.ErrNullPointer, "name is null");
            }

            int byteCount = Encoding.UTF8.GetByteCount(name);
            Span<byte> nameBuf = byteCount < 256 ? stackalloc byte[byteCount + 1] : new byte[byteCount + 1];
            NativeMethodsFoundation.WriteUtf8NullTerminated(name, nameBuf);

            uint vid = 0;
            IntPtr rawExpr = IntPtr.Zero;
            fixed (byte* pName = nameBuf)
            {
                uint st = NativeMethodsGraph.synop_sym_engine_new_var(
                    _handle, pName, minVal, maxVal, &vid, &rawExpr
                );
                return st == 0u
                    ? SynopResult<SymVar>.Ok(new SymVar(vid, new SymExpr(rawExpr)))
                    : SynopResult<SymVar>.FromLastError(st);
            }
        }

        public SynopUnitResult AddGeConstraint(SymExpr expr, long lb)
        {
            if (expr == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "expr is null"));
            }
            uint st = NativeMethodsGraph.synop_sym_engine_add_ge_constraint(_handle, expr.RawHandle, lb);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<SymBounds> BoundsOf(SymExpr expr)
        {
            if (expr == null)
            {
                return SynopResult<SymBounds>.Err(SynopStatus.ErrNullPointer, "expr is null");
            }
            SynopSymBoundsNative raw = default;
            uint st = NativeMethodsGraph.synop_sym_engine_bounds_of(_handle, expr.RawHandle, &raw);
            return st == 0u
                ? SynopResult<SymBounds>.Ok(new SymBounds(raw))
                : SynopResult<SymBounds>.FromLastError(st);
        }

        public unsafe SynopResult<long> Eval(SymExpr expr, ReadOnlySpan<SymBinding> bindings)
        {
            if (expr == null)
            {
                return SynopResult<long>.Err(SynopStatus.ErrNullPointer, "expr is null");
            }

            int count = bindings.Length;
            Span<SynopSymBindingNative> rawBindings = count <= 16
                ? stackalloc SynopSymBindingNative[count]
                : new SynopSymBindingNative[count];
            for (int i = 0; i < count; i++)
            {
                rawBindings[i] = bindings[i].ToNative();
            }

            long val = 0;
            fixed (SynopSymBindingNative* pBindings = rawBindings)
            {
                uint st = NativeMethodsGraph.synop_sym_engine_eval(
                    _handle, expr.RawHandle, pBindings, (nuint)count, &val
                );
                return st == 0u ? SynopResult<long>.Ok(val) : SynopResult<long>.FromLastError(st);
            }
        }
    }

    // ============================================================================
    // 8. Top-Level Autodiff, Native AVX2 Codegen, SPIR-V & 59-Symbol Catalog
    // ============================================================================

    public static class GraphCompiler
    {
        public static unsafe SynopResult<IrGraph> BuildMseBackward(
            IrGraph graph,
            uint predVal,
            uint targetVal,
            bool enableCheckpointing = false)
        {
            if (graph == null)
            {
                return SynopResult<IrGraph>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_build_mse_backward(
                graph.RawHandle, predVal, targetVal, enableCheckpointing, &raw
            );
            return st == 0u
                ? SynopResult<IrGraph>.Ok(new IrGraph(raw))
                : SynopResult<IrGraph>.FromLastError(st);
        }

        public static unsafe SynopResult<IrGraph> BuildCeBackward(
            IrGraph graph,
            uint logitsVal,
            uint targetsVal,
            bool enableCheckpointing = false)
        {
            if (graph == null)
            {
                return SynopResult<IrGraph>.Err(SynopStatus.ErrNullPointer, "graph is null");
            }

            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsGraph.synop_graph_build_ce_backward(
                graph.RawHandle, logitsVal, targetsVal, enableCheckpointing, &raw
            );
            return st == 0u
                ? SynopResult<IrGraph>.Ok(new IrGraph(raw))
                : SynopResult<IrGraph>.FromLastError(st);
        }

        public static unsafe SynopResult<byte[]> EmitX86_64Avx2AddKernel(uint totalElems = 1024u)
        {
            nuint len = 0;
            uint st = NativeMethodsGraph.synop_graph_emit_x86_64_avx2_add_kernel(
                totalElems, null, 0, &len
            );
            if (st != 0u) return SynopResult<byte[]>.FromLastError(st);

            int count = checked((int)len);
            byte[] code = count > 0 ? new byte[count] : Array.Empty<byte>();
            if (count > 0)
            {
                fixed (byte* pCode = code)
                {
                    st = NativeMethodsGraph.synop_graph_emit_x86_64_avx2_add_kernel(
                        totalElems, pCode, (nuint)count, &len
                    );
                    if (st != 0u) return SynopResult<byte[]>.FromLastError(st);
                }
                if ((int)len != count)
                {
                    Array.Resize(ref code, checked((int)len));
                }
            }
            return SynopResult<byte[]>.Ok(code);
        }

        public static unsafe SynopResult<uint> VerifySpirvBinary(ReadOnlySpan<byte> bytes)
        {
            uint words = 0;
            fixed (byte* pBytes = bytes)
            {
                uint st = NativeMethodsGraph.synop_graph_verify_spirv_binary(
                    pBytes, (nuint)bytes.Length, &words
                );
                return st == 0u ? SynopResult<uint>.Ok(words) : SynopResult<uint>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<GraphCompilerCatalog> CompilerCatalog()
        {
            SynopGraphCompilerCatalogNative raw = default;
            uint st = NativeMethodsGraph.synop_graph_compiler_catalog(&raw);
            return st == 0u
                ? SynopResult<GraphCompilerCatalog>.Ok(new GraphCompilerCatalog(&raw))
                : SynopResult<GraphCompilerCatalog>.FromLastError(st);
        }
    }
}
