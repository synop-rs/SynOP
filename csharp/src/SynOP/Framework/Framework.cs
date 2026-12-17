using System;
using System.Collections.Generic;
using System.Text;
using System.Threading;
using SynOP.Native;
using SynOP.Safety;

namespace SynOP.Framework
{
    // ========================================================================
    // Enums & Managed Value Structs Mirroring Layer 6 `synop-framework::core`
    // ========================================================================

    /// <summary>Matches `SYNOP_CALLBACK_ACTION_*` constants in `synop_c_framework.h`.</summary>
    public enum CallbackAction : uint
    {
        Continue = 0u,
        StopTraining = 1u,
    }

    /// <summary>Managed configuration mirroring `SynopTrainConfigInfo` (80B C99 POD).</summary>
    public readonly struct TrainConfigInfo
    {
        public readonly ulong MaxSteps;
        public readonly ulong GradAccumSteps;
        public readonly double LearningRate;
        public readonly double? MaxGradNorm;
        public readonly ulong Seed;
        public readonly ulong LogEvery;
        public readonly ulong? EvalEvery;
        public readonly ulong? CheckpointEvery;
        public readonly ulong? WeightSyncEvery;

        public TrainConfigInfo(
            ulong maxSteps,
            ulong gradAccumSteps,
            double learningRate,
            double? maxGradNorm,
            ulong seed,
            ulong logEvery,
            ulong? evalEvery,
            ulong? checkpointEvery,
            ulong? weightSyncEvery)
        {
            MaxSteps = maxSteps;
            GradAccumSteps = gradAccumSteps;
            LearningRate = learningRate;
            MaxGradNorm = maxGradNorm;
            Seed = seed;
            LogEvery = logEvery;
            EvalEvery = evalEvery;
            CheckpointEvery = checkpointEvery;
            WeightSyncEvery = weightSyncEvery;
        }

        internal TrainConfigInfo(SynopTrainConfigInfoNative raw)
        {
            MaxSteps = raw.MaxSteps;
            GradAccumSteps = raw.GradAccumSteps;
            LearningRate = raw.LearningRate;
            MaxGradNorm = raw.HasMaxGradNorm != 0 ? (double?)raw.MaxGradNorm : null;
            Seed = raw.Seed;
            LogEvery = raw.LogEvery;
            EvalEvery = raw.HasEvalEvery != 0 ? (ulong?)raw.EvalEvery : null;
            CheckpointEvery = raw.HasCheckpointEvery != 0 ? (ulong?)raw.CheckpointEvery : null;
            WeightSyncEvery = raw.HasWeightSyncEvery != 0 ? (ulong?)raw.WeightSyncEvery : null;
        }

        internal SynopTrainConfigInfoNative ToNative()
        {
            SynopTrainConfigInfoNative raw = default;
            raw.MaxSteps = MaxSteps;
            raw.GradAccumSteps = GradAccumSteps;
            raw.LearningRate = LearningRate;
            raw.MaxGradNorm = MaxGradNorm.GetValueOrDefault(0.0);
            raw.Seed = Seed;
            raw.LogEvery = LogEvery;
            raw.EvalEvery = EvalEvery.GetValueOrDefault(0ul);
            raw.CheckpointEvery = CheckpointEvery.GetValueOrDefault(0ul);
            raw.WeightSyncEvery = WeightSyncEvery.GetValueOrDefault(0ul);
            raw.HasMaxGradNorm = MaxGradNorm.HasValue ? (byte)1 : (byte)0;
            raw.HasEvalEvery = EvalEvery.HasValue ? (byte)1 : (byte)0;
            raw.HasCheckpointEvery = CheckpointEvery.HasValue ? (byte)1 : (byte)0;
            raw.HasWeightSyncEvery = WeightSyncEvery.HasValue ? (byte)1 : (byte)0;
            return raw;
        }
    }

    /// <summary>Managed key-value metric entry mirroring `SynopMetricEntry` (72B C99 POD).</summary>
    public readonly struct MetricEntry
    {
        public readonly string Key;
        public readonly double Value;

        public MetricEntry(string key, double value)
        {
            Key = key ?? string.Empty;
            Value = value;
        }

        internal static unsafe MetricEntry FromNative(SynopMetricEntryNative raw)
        {
            return new MetricEntry(NativeMethodsFoundation.DecodeFixedUtf8(raw.Key, 64), raw.Value);
        }
    }

    /// <summary>Managed metadata snapshot mirroring `SynopCheckpointMetaInfo` (160B C99 POD).</summary>
    public readonly struct CheckpointMetaInfo
    {
        public readonly ulong Step;
        public readonly ulong WeightGeneration;
        public readonly uint ParamCount;
        public readonly uint MetricCount;
        public readonly uint ExtraCount;
        public readonly string Tag;

        internal static unsafe CheckpointMetaInfo FromNative(SynopCheckpointMetaInfoNative raw)
        {
            return new CheckpointMetaInfo(
                raw.Step,
                raw.WeightGeneration,
                raw.ParamCount,
                raw.MetricCount,
                raw.ExtraCount,
                NativeMethodsFoundation.DecodeFixedUtf8(raw.Tag, 128));
        }

        private CheckpointMetaInfo(
            ulong step,
            ulong weightGeneration,
            uint paramCount,
            uint metricCount,
            uint extraCount,
            string tag)
        {
            Step = step;
            WeightGeneration = weightGeneration;
            ParamCount = paramCount;
            MetricCount = metricCount;
            ExtraCount = extraCount;
            Tag = tag;
        }
    }

    /// <summary>Managed step summary metadata mirroring `SynopStepSummaryInfo` (40B C99 POD).</summary>
    public readonly struct StepSummaryInfo
    {
        public readonly ulong Step;
        public readonly double Loss;
        public readonly double GradNorm;
        public readonly ulong WeightGeneration;
        public readonly uint MetricCount;

        internal StepSummaryInfo(SynopStepSummaryInfoNative raw)
        {
            Step = raw.Step;
            Loss = raw.Loss;
            GradNorm = raw.GradNorm;
            WeightGeneration = raw.WeightGeneration;
            MetricCount = raw.MetricCount;
        }
    }

    /// <summary>Managed train run summary metadata mirroring `SynopTrainRunSummaryInfo` (32B C99 POD).</summary>
    public readonly struct TrainRunSummaryInfo
    {
        public readonly ulong TotalSteps;
        public readonly double FinalLoss;
        public readonly ulong FinalWeightGeneration;
        public readonly uint MetricCount;
        public readonly bool StoppedEarly;

        internal TrainRunSummaryInfo(SynopTrainRunSummaryInfoNative raw)
        {
            TotalSteps = raw.TotalSteps;
            FinalLoss = raw.FinalLoss;
            FinalWeightGeneration = raw.FinalWeightGeneration;
            MetricCount = raw.MetricCount;
            StoppedEarly = raw.StoppedEarly != 0;
        }
    }

    /// <summary>Managed runtime catalog mirroring `SynopFrameworkCatalog` (32B C99 POD).</summary>
    public readonly struct FrameworkCatalog
    {
        public readonly uint PubUseSymbolCount;
        public readonly uint CallbackActionCount;
        public readonly uint TrainEventKindCount;
        public readonly uint TrainConfigBytes;
        public readonly uint GradAccumBytes;
        public readonly uint StepSummaryBytes;
        public readonly uint TrainRunSummaryBytes;
        public readonly uint CheckpointMetaBytes;

        internal FrameworkCatalog(SynopFrameworkCatalogNative raw)
        {
            PubUseSymbolCount = raw.PubUseSymbolCount;
            CallbackActionCount = raw.CallbackActionCount;
            TrainEventKindCount = raw.TrainEventKindCount;
            TrainConfigBytes = raw.TrainConfigBytes;
            GradAccumBytes = raw.GradAccumBytes;
            StepSummaryBytes = raw.StepSummaryBytes;
            TrainRunSummaryBytes = raw.TrainRunSummaryBytes;
            CheckpointMetaBytes = raw.CheckpointMetaBytes;
        }
    }

    /// <summary>Named parameter tensor slice passed to `InMemoryCheckpointStore.Save`.</summary>
    public readonly struct CheckpointParam
    {
        public readonly string Name;
        public readonly float[] Values;

        public CheckpointParam(string name, float[] values)
        {
            Name = name ?? string.Empty;
            Values = values ?? Array.Empty<float>();
        }
    }

    /// <summary>Recorded step entry returned by `HistoryCallback.StepHistory`.</summary>
    public readonly struct StepHistoryEntry
    {
        public readonly nuint Step;
        public readonly MetricEntry[] Metrics;

        public StepHistoryEntry(nuint step, MetricEntry[] metrics)
        {
            Step = step;
            Metrics = metrics ?? Array.Empty<MetricEntry>();
        }
    }

    // ========================================================================
    // Internal UTF-8 & Contiguous Buffer Helpers (Zero-StackOverflow, IL2CPP-Safe)
    // ========================================================================

    internal static class FrameworkMarshal
    {
        internal static byte[] EncodeUtf8Z(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return new byte[1];
            }
            int byteCount = Encoding.UTF8.GetByteCount(value);
            byte[] buf = new byte[byteCount + 1];
            Encoding.UTF8.GetBytes(value, 0, value.Length, buf, 0);
            buf[byteCount] = 0;
            return buf;
        }

        internal static void PackMetrics(
            IReadOnlyList<MetricEntry>? metrics,
            out byte[] keyUtf8Blob,
            out int[] keyOffsets,
            out double[] values,
            out int count)
        {
            count = metrics == null ? 0 : metrics.Count;
            if (count == 0)
            {
                keyUtf8Blob = Array.Empty<byte>();
                keyOffsets = Array.Empty<int>();
                values = Array.Empty<double>();
                return;
            }

            int totalBytes = 0;
            for (int i = 0; i < count; i++)
            {
                string key = metrics![i].Key ?? string.Empty;
                totalBytes += (key.Length > 0 ? Encoding.UTF8.GetByteCount(key) : 0) + 1;
            }

            keyUtf8Blob = new byte[totalBytes];
            keyOffsets = new int[count];
            values = new double[count];
            int cursor = 0;
            for (int i = 0; i < count; i++)
            {
                keyOffsets[i] = cursor;
                string key = metrics![i].Key ?? string.Empty;
                if (key.Length > 0)
                {
                    cursor += Encoding.UTF8.GetBytes(key, 0, key.Length, keyUtf8Blob, cursor);
                }
                keyUtf8Blob[cursor++] = 0;
                values[i] = metrics[i].Value;
            }
        }

        internal static void PackParams(
            IReadOnlyList<CheckpointParam>? parameters,
            out byte[] nameUtf8Blob,
            out int[] nameOffsets,
            out float[] flatValues,
            out int[] valueOffsets,
            out nuint[] valueLens,
            out int count)
        {
            count = parameters == null ? 0 : parameters.Count;
            if (count == 0)
            {
                nameUtf8Blob = Array.Empty<byte>();
                nameOffsets = Array.Empty<int>();
                flatValues = Array.Empty<float>();
                valueOffsets = Array.Empty<int>();
                valueLens = Array.Empty<nuint>();
                return;
            }

            int totalNameBytes = 0;
            int totalFloats = 0;
            for (int i = 0; i < count; i++)
            {
                string name = parameters![i].Name ?? string.Empty;
                totalNameBytes += (name.Length > 0 ? Encoding.UTF8.GetByteCount(name) : 0) + 1;
                float[] vals = parameters[i].Values ?? Array.Empty<float>();
                totalFloats += vals.Length;
            }

            nameUtf8Blob = new byte[totalNameBytes];
            nameOffsets = new int[count];
            flatValues = totalFloats > 0 ? new float[totalFloats] : Array.Empty<float>();
            valueOffsets = new int[count];
            valueLens = new nuint[count];

            int nameCursor = 0;
            int valCursor = 0;
            for (int i = 0; i < count; i++)
            {
                nameOffsets[i] = nameCursor;
                string name = parameters![i].Name ?? string.Empty;
                if (name.Length > 0)
                {
                    nameCursor += Encoding.UTF8.GetBytes(name, 0, name.Length, nameUtf8Blob, nameCursor);
                }
                nameUtf8Blob[nameCursor++] = 0;

                float[] vals = parameters[i].Values ?? Array.Empty<float>();
                valueOffsets[i] = valCursor;
                valueLens[i] = (nuint)vals.Length;
                if (vals.Length > 0)
                {
                    Array.Copy(vals, 0, flatValues, valCursor, vals.Length);
                    valCursor += vals.Length;
                }
            }
        }
    }

    // ========================================================================
    // 1. TrainConfig (`SynopTrainConfigHandle`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopTrainConfigHandle`.</summary>
    public sealed class TrainConfig : IDisposable
    {
        private IntPtr _handle;

        internal TrainConfig(IntPtr rawHandle)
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

        ~TrainConfig()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_train_config_free(h);
            }
        }

        public static unsafe SynopResult<TrainConfigInfo> DefaultInfo()
        {
            SynopTrainConfigInfoNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_train_config_default_info(&raw);
            return st == 0u
                ? SynopResult<TrainConfigInfo>.Ok(new TrainConfigInfo(raw))
                : SynopResult<TrainConfigInfo>.FromLastError(st);
        }

        public static unsafe SynopResult<TrainConfig> CreateDefault()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_train_config_new(null, &raw);
            return st == 0u
                ? SynopResult<TrainConfig>.Ok(new TrainConfig(raw))
                : SynopResult<TrainConfig>.FromLastError(st);
        }

        public static unsafe SynopResult<TrainConfig> Create(TrainConfigInfo info)
        {
            SynopTrainConfigInfoNative native = info.ToNative();
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_train_config_new(&native, &raw);
            return st == 0u
                ? SynopResult<TrainConfig>.Ok(new TrainConfig(raw))
                : SynopResult<TrainConfig>.FromLastError(st);
        }

        public unsafe SynopResult<TrainConfigInfo> Info()
        {
            SynopTrainConfigInfoNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_train_config_info(_handle, &raw);
            return st == 0u
                ? SynopResult<TrainConfigInfo>.Ok(new TrainConfigInfo(raw))
                : SynopResult<TrainConfigInfo>.FromLastError(st);
        }

        public SynopUnitResult Validate()
        {
            uint st = NativeMethodsFramework.synop_framework_train_config_validate(_handle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }

    // ========================================================================
    // 2. GradAccumController (`SynopGradAccumHandle`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopGradAccumHandle`.</summary>
    public sealed class GradAccumController : IDisposable
    {
        private IntPtr _handle;

        internal GradAccumController(IntPtr rawHandle)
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

        ~GradAccumController()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_grad_accum_free(h);
            }
        }

        public static unsafe SynopResult<GradAccumController> Create(nuint accumSteps)
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_grad_accum_new(accumSteps, &raw);
            return st == 0u
                ? SynopResult<GradAccumController>.Ok(new GradAccumController(raw))
                : SynopResult<GradAccumController>.FromLastError(st);
        }

        public unsafe SynopResult<bool> RecordMicroStep()
        {
            byte shouldStep = 0;
            uint st = NativeMethodsFramework.synop_framework_grad_accum_record_micro_step(_handle, &shouldStep);
            return st == 0u
                ? SynopResult<bool>.Ok(shouldStep != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> OptimizerStep()
        {
            nuint step = 0;
            uint st = NativeMethodsFramework.synop_framework_grad_accum_optimizer_step(_handle, &step);
            return st == 0u
                ? SynopResult<nuint>.Ok(step)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<float> AccumScale()
        {
            float scale = 0.0f;
            uint st = NativeMethodsFramework.synop_framework_grad_accum_scale(_handle, &scale);
            return st == 0u
                ? SynopResult<float>.Ok(scale)
                : SynopResult<float>.FromLastError(st);
        }
    }

    // ========================================================================
    // 3. MetricMap (`SynopMetricMapHandle`)
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopMetricMapHandle`.</summary>
    public sealed class MetricMap : IDisposable
    {
        private IntPtr _handle;

        internal MetricMap(IntPtr rawHandle)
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

        ~MetricMap()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_metric_map_free(h);
            }
        }

        public static unsafe SynopResult<MetricMap> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_metric_map_new(&raw);
            return st == 0u
                ? SynopResult<MetricMap>.Ok(new MetricMap(raw))
                : SynopResult<MetricMap>.FromLastError(st);
        }

        public unsafe SynopUnitResult Insert(string key, double value)
        {
            if (key == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "key is null"));
            }
            byte[] keyBytes = FrameworkMarshal.EncodeUtf8Z(key);
            fixed (byte* pKey = keyBytes)
            {
                uint st = NativeMethodsFramework.synop_framework_metric_map_insert(_handle, pKey, value);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<double?> Get(string key)
        {
            if (key == null)
            {
                return SynopResult<double?>.Err(SynopStatus.ErrNullPointer, "key is null");
            }
            byte[] keyBytes = FrameworkMarshal.EncodeUtf8Z(key);
            double val = 0.0;
            byte found = 0;
            fixed (byte* pKey = keyBytes)
            {
                uint st = NativeMethodsFramework.synop_framework_metric_map_get(_handle, pKey, &val, &found);
                if (st != 0u)
                {
                    return SynopResult<double?>.FromLastError(st);
                }
                return SynopResult<double?>.Ok(found != 0 ? (double?)val : null);
            }
        }

        public unsafe SynopResult<nuint> Len()
        {
            nuint len = 0;
            uint st = NativeMethodsFramework.synop_framework_metric_map_len(_handle, &len);
            return st == 0u
                ? SynopResult<nuint>.Ok(len)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<MetricEntry> EntryAt(nuint index)
        {
            SynopMetricEntryNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_metric_map_entry_at(_handle, index, &raw);
            return st == 0u
                ? SynopResult<MetricEntry>.Ok(MetricEntry.FromNative(raw))
                : SynopResult<MetricEntry>.FromLastError(st);
        }

        public unsafe SynopUnitResult ExtendWithPrefix(string prefix, MetricMap other)
        {
            if (prefix == null || other == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "prefix or other is null"));
            }
            byte[] prefixBytes = FrameworkMarshal.EncodeUtf8Z(prefix);
            fixed (byte* pPrefix = prefixBytes)
            {
                uint st = NativeMethodsFramework.synop_framework_metric_map_extend_with_prefix(
                    _handle, pPrefix, other.RawHandle);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 4. CheckpointSnapshot & InMemoryCheckpointStore
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopCheckpointSnapshotHandle`.</summary>
    public sealed class CheckpointSnapshot : IDisposable
    {
        private IntPtr _handle;

        internal CheckpointSnapshot(IntPtr rawHandle)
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

        ~CheckpointSnapshot()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_checkpoint_snapshot_free(h);
            }
        }

        public unsafe SynopResult<CheckpointMetaInfo> Meta()
        {
            SynopCheckpointMetaInfoNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_meta(_handle, &raw);
            return st == 0u
                ? SynopResult<CheckpointMetaInfo>.Ok(CheckpointMetaInfo.FromNative(raw))
                : SynopResult<CheckpointMetaInfo>.FromLastError(st);
        }

        public unsafe SynopResult<string> ParamNameAt(nuint index)
        {
            nuint len = 0;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_param_name_at(
                _handle, index, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen == 0)
            {
                return SynopResult<string>.Ok(string.Empty);
            }
            byte[] buf = new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                nuint written = 0;
                st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_param_name_at(
                    _handle, index, pBuf, (nuint)buf.Length, &written);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
                return SynopResult<string>.Ok(Encoding.UTF8.GetString(pBuf, checked((int)written)));
            }
        }

        public unsafe SynopResult<float[]> ParamValuesAt(nuint index)
        {
            nuint len = 0;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_param_copy_at(
                _handle, index, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<float[]>.FromLastError(st);
            }
            int count = checked((int)len);
            if (count == 0)
            {
                return SynopResult<float[]>.Ok(Array.Empty<float>());
            }
            float[] outData = new float[count];
            fixed (float* pOut = outData)
            {
                nuint copied = 0;
                st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_param_copy_at(
                    _handle, index, pOut, (nuint)outData.Length, &copied);
                if (st != 0u)
                {
                    return SynopResult<float[]>.FromLastError(st);
                }
                return SynopResult<float[]>.Ok(outData);
            }
        }

        public unsafe SynopResult<MetricEntry> MetricAt(nuint index)
        {
            SynopMetricEntryNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_snapshot_metric_at(_handle, index, &raw);
            return st == 0u
                ? SynopResult<MetricEntry>.Ok(MetricEntry.FromNative(raw))
                : SynopResult<MetricEntry>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopCheckpointStoreHandle`.</summary>
    public sealed class InMemoryCheckpointStore : IDisposable
    {
        private IntPtr _handle;

        internal InMemoryCheckpointStore(IntPtr rawHandle)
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

        ~InMemoryCheckpointStore()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_checkpoint_store_free(h);
            }
        }

        public static unsafe SynopResult<InMemoryCheckpointStore> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_store_new(&raw);
            return st == 0u
                ? SynopResult<InMemoryCheckpointStore>.Ok(new InMemoryCheckpointStore(raw))
                : SynopResult<InMemoryCheckpointStore>.FromLastError(st);
        }

        public unsafe SynopResult<string> Save(
            string tag,
            nuint step,
            ulong weightGeneration,
            IReadOnlyList<CheckpointParam>? parameters,
            IReadOnlyList<MetricEntry>? metrics = null)
        {
            if (tag == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrNullPointer, "tag is null");
            }
            byte[] tagBytes = FrameworkMarshal.EncodeUtf8Z(tag);
            FrameworkMarshal.PackParams(
                parameters,
                out byte[] nameBlob,
                out int[] nameOffsets,
                out float[] flatValues,
                out int[] valueOffsets,
                out nuint[] valueLens,
                out int paramCount);
            FrameworkMarshal.PackMetrics(
                metrics,
                out byte[] keyBlob,
                out int[] keyOffsets,
                out double[] metricVals,
                out int metricCount);

            IntPtr[] paramNamePtrs = paramCount > 0 ? new IntPtr[paramCount] : Array.Empty<IntPtr>();
            IntPtr[] paramValPtrs = paramCount > 0 ? new IntPtr[paramCount] : Array.Empty<IntPtr>();
            IntPtr[] metricKeyPtrs = metricCount > 0 ? new IntPtr[metricCount] : Array.Empty<IntPtr>();
            byte[] outTagBuf = new byte[256];

            fixed (byte* pTag = tagBytes)
            fixed (byte* pNameBlob = nameBlob)
            fixed (float* pFlatVals = flatValues)
            fixed (nuint* pValLens = valueLens)
            fixed (IntPtr* pParamNamePtrs = paramNamePtrs)
            fixed (IntPtr* pParamValPtrs = paramValPtrs)
            fixed (byte* pKeyBlob = keyBlob)
            fixed (double* pMetricVals = metricVals)
            fixed (IntPtr* pMetricKeyPtrs = metricKeyPtrs)
            fixed (byte* pOutTag = outTagBuf)
            {
                for (int i = 0; i < paramCount; i++)
                {
                    paramNamePtrs[i] = (IntPtr)(pNameBlob + nameOffsets[i]);
                    paramValPtrs[i] = valueLens[i] > 0 ? (IntPtr)(pFlatVals + valueOffsets[i]) : IntPtr.Zero;
                }
                for (int i = 0; i < metricCount; i++)
                {
                    metricKeyPtrs[i] = (IntPtr)(pKeyBlob + keyOffsets[i]);
                }

                nuint outTagLen = 0;
                uint st = NativeMethodsFramework.synop_framework_checkpoint_store_save(
                    _handle,
                    pTag,
                    step,
                    weightGeneration,
                    paramCount > 0 ? (byte**)pParamNamePtrs : null,
                    paramCount > 0 ? (float**)pParamValPtrs : null,
                    paramCount > 0 ? pValLens : null,
                    (nuint)paramCount,
                    metricCount > 0 ? (byte**)pMetricKeyPtrs : null,
                    metricCount > 0 ? pMetricVals : null,
                    (nuint)metricCount,
                    pOutTag,
                    (nuint)outTagBuf.Length,
                    &outTagLen);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
                return SynopResult<string>.Ok(Encoding.UTF8.GetString(pOutTag, checked((int)outTagLen)));
            }
        }

        public unsafe SynopResult<CheckpointSnapshot> Load(string tag)
        {
            if (tag == null)
            {
                return SynopResult<CheckpointSnapshot>.Err(SynopStatus.ErrNullPointer, "tag is null");
            }
            byte[] tagBytes = FrameworkMarshal.EncodeUtf8Z(tag);
            IntPtr raw = IntPtr.Zero;
            fixed (byte* pTag = tagBytes)
            {
                uint st = NativeMethodsFramework.synop_framework_checkpoint_store_load(_handle, pTag, &raw);
                return st == 0u
                    ? SynopResult<CheckpointSnapshot>.Ok(new CheckpointSnapshot(raw))
                    : SynopResult<CheckpointSnapshot>.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> ListTagsCount()
        {
            nuint count = 0;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_store_list_tags_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<string> ListTagAt(nuint index)
        {
            nuint len = 0;
            uint st = NativeMethodsFramework.synop_framework_checkpoint_store_list_tag_at(
                _handle, index, null, 0, &len);
            if (st != 0u)
            {
                return SynopResult<string>.FromLastError(st);
            }
            int byteLen = checked((int)len);
            if (byteLen == 0)
            {
                return SynopResult<string>.Ok(string.Empty);
            }
            byte[] buf = new byte[byteLen + 1];
            fixed (byte* pBuf = buf)
            {
                nuint written = 0;
                st = NativeMethodsFramework.synop_framework_checkpoint_store_list_tag_at(
                    _handle, index, pBuf, (nuint)buf.Length, &written);
                if (st != 0u)
                {
                    return SynopResult<string>.FromLastError(st);
                }
                return SynopResult<string>.Ok(Encoding.UTF8.GetString(pBuf, checked((int)written)));
            }
        }

        public SynopResult<string[]> ListTags()
        {
            SynopResult<nuint> countRes = ListTagsCount();
            if (countRes.IsErr)
            {
                return SynopResult<string[]>.Err(countRes.Error);
            }
            int n = checked((int)countRes.Value);
            string[] tags = new string[n];
            for (int i = 0; i < n; i++)
            {
                SynopResult<string> tagRes = ListTagAt((nuint)i);
                if (tagRes.IsErr)
                {
                    return SynopResult<string[]>.Err(tagRes.Error);
                }
                tags[i] = tagRes.Value;
            }
            return SynopResult<string[]>.Ok(tags);
        }
    }

    // ========================================================================
    // 5. HistoryCallback & CallbackChain
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopHistoryCallbackHandle`.</summary>
    public sealed class HistoryCallback : IDisposable
    {
        private IntPtr _handle;

        internal HistoryCallback(IntPtr rawHandle)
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

        ~HistoryCallback()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_history_callback_free(h);
            }
        }

        public static unsafe SynopResult<HistoryCallback> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_history_callback_new(&raw);
            return st == 0u
                ? SynopResult<HistoryCallback>.Ok(new HistoryCallback(raw))
                : SynopResult<HistoryCallback>.FromLastError(st);
        }

        public unsafe SynopUnitResult RecordStep(
            nuint step,
            double loss,
            IReadOnlyList<MetricEntry>? metrics = null)
        {
            FrameworkMarshal.PackMetrics(
                metrics,
                out byte[] keyBlob,
                out int[] keyOffsets,
                out double[] metricVals,
                out int metricCount);
            IntPtr[] metricKeyPtrs = metricCount > 0 ? new IntPtr[metricCount] : Array.Empty<IntPtr>();
            fixed (byte* pKeyBlob = keyBlob)
            fixed (double* pMetricVals = metricVals)
            fixed (IntPtr* pMetricKeyPtrs = metricKeyPtrs)
            {
                for (int i = 0; i < metricCount; i++)
                {
                    metricKeyPtrs[i] = (IntPtr)(pKeyBlob + keyOffsets[i]);
                }
                uint st = NativeMethodsFramework.synop_framework_history_callback_record_step(
                    _handle,
                    step,
                    loss,
                    metricCount > 0 ? (byte**)pMetricKeyPtrs : null,
                    metricCount > 0 ? pMetricVals : null,
                    (nuint)metricCount);
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public unsafe SynopResult<nuint> StepCount()
        {
            nuint count = 0;
            uint st = NativeMethodsFramework.synop_framework_history_callback_step_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<(nuint Step, nuint MetricCount)> StepInfoAt(nuint index)
        {
            nuint step = 0;
            nuint metricCount = 0;
            uint st = NativeMethodsFramework.synop_framework_history_callback_step_info_at(
                _handle, index, &step, &metricCount);
            return st == 0u
                ? SynopResult<(nuint Step, nuint MetricCount)>.Ok((step, metricCount))
                : SynopResult<(nuint Step, nuint MetricCount)>.FromLastError(st);
        }

        public unsafe SynopResult<MetricEntry> StepMetricAt(nuint stepIndex, nuint metricIndex)
        {
            SynopMetricEntryNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_history_callback_step_metric_at(
                _handle, stepIndex, metricIndex, &raw);
            return st == 0u
                ? SynopResult<MetricEntry>.Ok(MetricEntry.FromNative(raw))
                : SynopResult<MetricEntry>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> SyncCount()
        {
            nuint count = 0;
            uint st = NativeMethodsFramework.synop_framework_history_callback_sync_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public unsafe SynopResult<nuint> CheckpointCount()
        {
            nuint count = 0;
            uint st = NativeMethodsFramework.synop_framework_history_callback_checkpoint_count(_handle, &count);
            return st == 0u
                ? SynopResult<nuint>.Ok(count)
                : SynopResult<nuint>.FromLastError(st);
        }

        public SynopResult<StepHistoryEntry[]> StepHistory()
        {
            SynopResult<nuint> countRes = StepCount();
            if (countRes.IsErr)
            {
                return SynopResult<StepHistoryEntry[]>.Err(countRes.Error);
            }
            int count = checked((int)countRes.Value);
            StepHistoryEntry[] entries = new StepHistoryEntry[count];
            for (int i = 0; i < count; i++)
            {
                SynopResult<(nuint Step, nuint MetricCount)> infoRes = StepInfoAt((nuint)i);
                if (infoRes.IsErr)
                {
                    return SynopResult<StepHistoryEntry[]>.Err(infoRes.Error);
                }
                int mCount = checked((int)infoRes.Value.MetricCount);
                MetricEntry[] mArr = new MetricEntry[mCount];
                for (int j = 0; j < mCount; j++)
                {
                    SynopResult<MetricEntry> mRes = StepMetricAt((nuint)i, (nuint)j);
                    if (mRes.IsErr)
                    {
                        return SynopResult<StepHistoryEntry[]>.Err(mRes.Error);
                    }
                    mArr[j] = mRes.Value;
                }
                entries[i] = new StepHistoryEntry(infoRes.Value.Step, mArr);
            }
            return SynopResult<StepHistoryEntry[]>.Ok(entries);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopCallbackChainHandle`.</summary>
    public sealed class CallbackChain : IDisposable
    {
        private IntPtr _handle;

        internal CallbackChain(IntPtr rawHandle)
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

        ~CallbackChain()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_callback_chain_free(h);
            }
        }

        public static unsafe SynopResult<CallbackChain> Create()
        {
            IntPtr raw = IntPtr.Zero;
            uint st = NativeMethodsFramework.synop_framework_callback_chain_new(&raw);
            return st == 0u
                ? SynopResult<CallbackChain>.Ok(new CallbackChain(raw))
                : SynopResult<CallbackChain>.FromLastError(st);
        }

        public SynopUnitResult PushHistory(HistoryCallback history)
        {
            if (history == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "history is null"));
            }
            uint st = NativeMethodsFramework.synop_framework_callback_chain_push_history(_handle, history.RawHandle);
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }

        public unsafe SynopResult<bool> IsEmpty()
        {
            byte empty = 1;
            uint st = NativeMethodsFramework.synop_framework_callback_chain_is_empty(_handle, &empty);
            return st == 0u
                ? SynopResult<bool>.Ok(empty != 0)
                : SynopResult<bool>.FromLastError(st);
        }

        public unsafe SynopResult<CallbackAction> EmitStepEnd(
            nuint step,
            double loss,
            IReadOnlyList<MetricEntry>? metrics = null)
        {
            FrameworkMarshal.PackMetrics(
                metrics,
                out byte[] keyBlob,
                out int[] keyOffsets,
                out double[] metricVals,
                out int metricCount);
            IntPtr[] metricKeyPtrs = metricCount > 0 ? new IntPtr[metricCount] : Array.Empty<IntPtr>();
            fixed (byte* pKeyBlob = keyBlob)
            fixed (double* pMetricVals = metricVals)
            fixed (IntPtr* pMetricKeyPtrs = metricKeyPtrs)
            {
                for (int i = 0; i < metricCount; i++)
                {
                    metricKeyPtrs[i] = (IntPtr)(pKeyBlob + keyOffsets[i]);
                }
                uint action = 0u;
                uint st = NativeMethodsFramework.synop_framework_callback_chain_emit_step_end(
                    _handle,
                    step,
                    loss,
                    metricCount > 0 ? (byte**)pMetricKeyPtrs : null,
                    metricCount > 0 ? pMetricVals : null,
                    (nuint)metricCount,
                    &action);
                return st == 0u
                    ? SynopResult<CallbackAction>.Ok((CallbackAction)action)
                    : SynopResult<CallbackAction>.FromLastError(st);
            }
        }

        public unsafe SynopResult<CallbackAction> EmitWeightSync(nuint step, ulong generation)
        {
            uint action = 0u;
            uint st = NativeMethodsFramework.synop_framework_callback_chain_emit_weight_sync(
                _handle, step, generation, &action);
            return st == 0u
                ? SynopResult<CallbackAction>.Ok((CallbackAction)action)
                : SynopResult<CallbackAction>.FromLastError(st);
        }

        public unsafe SynopResult<CallbackAction> EmitCheckpointSaved(nuint step, string tag)
        {
            if (tag == null)
            {
                return SynopResult<CallbackAction>.Err(SynopStatus.ErrNullPointer, "tag is null");
            }
            byte[] tagBytes = FrameworkMarshal.EncodeUtf8Z(tag);
            uint action = 0u;
            fixed (byte* pTag = tagBytes)
            {
                uint st = NativeMethodsFramework.synop_framework_callback_chain_emit_checkpoint_saved(
                    _handle, step, pTag, &action);
                return st == 0u
                    ? SynopResult<CallbackAction>.Ok((CallbackAction)action)
                    : SynopResult<CallbackAction>.FromLastError(st);
            }
        }
    }

    // ========================================================================
    // 6. StepSummary & TrainRunSummary
    // ========================================================================

    /// <summary>Deterministic IDisposable wrapper owning `SynopStepSummaryHandle`.</summary>
    public sealed class StepSummary : IDisposable
    {
        private IntPtr _handle;

        internal StepSummary(IntPtr rawHandle)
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

        ~StepSummary()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_step_summary_free(h);
            }
        }

        public static unsafe SynopResult<StepSummary> Create(
            nuint step,
            double loss,
            double gradNorm = 0.0,
            ulong weightGeneration = 0ul,
            IReadOnlyList<MetricEntry>? metrics = null)
        {
            FrameworkMarshal.PackMetrics(
                metrics,
                out byte[] keyBlob,
                out int[] keyOffsets,
                out double[] metricVals,
                out int metricCount);
            IntPtr[] metricKeyPtrs = metricCount > 0 ? new IntPtr[metricCount] : Array.Empty<IntPtr>();
            fixed (byte* pKeyBlob = keyBlob)
            fixed (double* pMetricVals = metricVals)
            fixed (IntPtr* pMetricKeyPtrs = metricKeyPtrs)
            {
                for (int i = 0; i < metricCount; i++)
                {
                    metricKeyPtrs[i] = (IntPtr)(pKeyBlob + keyOffsets[i]);
                }
                IntPtr raw = IntPtr.Zero;
                uint st = NativeMethodsFramework.synop_framework_step_summary_new(
                    step,
                    loss,
                    gradNorm,
                    weightGeneration,
                    metricCount > 0 ? (byte**)pMetricKeyPtrs : null,
                    metricCount > 0 ? pMetricVals : null,
                    (nuint)metricCount,
                    &raw);
                return st == 0u
                    ? SynopResult<StepSummary>.Ok(new StepSummary(raw))
                    : SynopResult<StepSummary>.FromLastError(st);
            }
        }

        public unsafe SynopResult<StepSummaryInfo> Info()
        {
            SynopStepSummaryInfoNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_step_summary_info(_handle, &raw);
            return st == 0u
                ? SynopResult<StepSummaryInfo>.Ok(new StepSummaryInfo(raw))
                : SynopResult<StepSummaryInfo>.FromLastError(st);
        }

        public unsafe SynopResult<MetricEntry> MetricAt(nuint index)
        {
            SynopMetricEntryNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_step_summary_metric_at(_handle, index, &raw);
            return st == 0u
                ? SynopResult<MetricEntry>.Ok(MetricEntry.FromNative(raw))
                : SynopResult<MetricEntry>.FromLastError(st);
        }
    }

    /// <summary>Deterministic IDisposable wrapper owning `SynopTrainRunSummaryHandle`.</summary>
    public sealed class TrainRunSummary : IDisposable
    {
        private IntPtr _handle;

        internal TrainRunSummary(IntPtr rawHandle)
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

        ~TrainRunSummary()
        {
            ReleaseInternal();
        }

        private void ReleaseInternal()
        {
            IntPtr h = Interlocked.Exchange(ref _handle, IntPtr.Zero);
            if (h != IntPtr.Zero)
            {
                NativeMethodsFramework.synop_framework_train_run_summary_free(h);
            }
        }

        public static unsafe SynopResult<TrainRunSummary> Create(
            nuint totalSteps,
            bool stoppedEarly,
            double finalLoss,
            ulong finalWeightGeneration = 0ul,
            IReadOnlyList<MetricEntry>? metrics = null)
        {
            FrameworkMarshal.PackMetrics(
                metrics,
                out byte[] keyBlob,
                out int[] keyOffsets,
                out double[] metricVals,
                out int metricCount);
            IntPtr[] metricKeyPtrs = metricCount > 0 ? new IntPtr[metricCount] : Array.Empty<IntPtr>();
            fixed (byte* pKeyBlob = keyBlob)
            fixed (double* pMetricVals = metricVals)
            fixed (IntPtr* pMetricKeyPtrs = metricKeyPtrs)
            {
                for (int i = 0; i < metricCount; i++)
                {
                    metricKeyPtrs[i] = (IntPtr)(pKeyBlob + keyOffsets[i]);
                }
                IntPtr raw = IntPtr.Zero;
                uint st = NativeMethodsFramework.synop_framework_train_run_summary_new(
                    totalSteps,
                    stoppedEarly,
                    finalLoss,
                    finalWeightGeneration,
                    metricCount > 0 ? (byte**)pMetricKeyPtrs : null,
                    metricCount > 0 ? pMetricVals : null,
                    (nuint)metricCount,
                    &raw);
                return st == 0u
                    ? SynopResult<TrainRunSummary>.Ok(new TrainRunSummary(raw))
                    : SynopResult<TrainRunSummary>.FromLastError(st);
            }
        }

        public unsafe SynopResult<TrainRunSummaryInfo> Info()
        {
            SynopTrainRunSummaryInfoNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_train_run_summary_info(_handle, &raw);
            return st == 0u
                ? SynopResult<TrainRunSummaryInfo>.Ok(new TrainRunSummaryInfo(raw))
                : SynopResult<TrainRunSummaryInfo>.FromLastError(st);
        }

        public unsafe SynopResult<MetricEntry> MetricAt(nuint index)
        {
            SynopMetricEntryNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_train_run_summary_metric_at(_handle, index, &raw);
            return st == 0u
                ? SynopResult<MetricEntry>.Ok(MetricEntry.FromNative(raw))
                : SynopResult<MetricEntry>.FromLastError(st);
        }
    }

    // ========================================================================
    // 7. Stateless Framework Operations & Runtime Catalog
    // ========================================================================

    /// <summary>Stateless Layer 6 core framework operations (`clip_grad_norm_l2`, `runtime_catalog`).</summary>
    public static class FrameworkOps
    {
        public static unsafe SynopResult<double> ClipGradNormL2(Span<float> grads, double maxNorm)
        {
            double preClipNorm = 0.0;
            fixed (float* pGrads = grads)
            {
                uint st = NativeMethodsFramework.synop_framework_clip_grad_norm_l2(
                    pGrads, (nuint)grads.Length, maxNorm, &preClipNorm);
                return st == 0u
                    ? SynopResult<double>.Ok(preClipNorm)
                    : SynopResult<double>.FromLastError(st);
            }
        }

        public static unsafe SynopResult<FrameworkCatalog> RuntimeCatalog()
        {
            SynopFrameworkCatalogNative raw = default;
            uint st = NativeMethodsFramework.synop_framework_runtime_catalog(&raw);
            return st == 0u
                ? SynopResult<FrameworkCatalog>.Ok(new FrameworkCatalog(raw))
                : SynopResult<FrameworkCatalog>.FromLastError(st);
        }
    }
}
