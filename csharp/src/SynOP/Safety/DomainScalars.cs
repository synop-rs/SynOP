using System;
using System.Runtime.InteropServices;
using SynOP.Native;

namespace SynOP.Safety
{
    /// <summary>4-byte guaranteed finite f32 (`!NaN &amp;&amp; !±Inf`), zero GC allocation.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct FiniteF32
    {
        public readonly float Value;
        private FiniteF32(float v) => Value = v;

        public static unsafe SynopResult<FiniteF32> TryNew(float v)
        {
            float outVal = 0f;
            uint st = NativeMethodsCore.synop_validate_finite_f32(v, &outVal);
            return st == 0u ? SynopResult<FiniteF32>.Ok(new FiniteF32(outVal)) : SynopResult<FiniteF32>.FromLastError(st);
        }
    }

    /// <summary>8-byte guaranteed finite f64 (`!NaN &amp;&amp; !±Inf`), zero GC allocation.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct FiniteF64
    {
        public readonly double Value;
        private FiniteF64(double v) => Value = v;

        public static unsafe SynopResult<FiniteF64> TryNew(double v)
        {
            double outVal = 0.0;
            uint st = NativeMethodsCore.synop_validate_finite_f64(v, &outVal);
            return st == 0u ? SynopResult<FiniteF64>.Ok(new FiniteF64(outVal)) : SynopResult<FiniteF64>.FromLastError(st);
        }
    }

    /// <summary>4-byte guaranteed strictly-positive finite f32 (`v &gt; 0 &amp;&amp; finite`).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct PositiveF32
    {
        public readonly float Value;
        private PositiveF32(float v) => Value = v;

        public static unsafe SynopResult<PositiveF32> TryNew(float v)
        {
            float outVal = 0f;
            uint st = NativeMethodsCore.synop_validate_positive_f32(v, &outVal);
            return st == 0u ? SynopResult<PositiveF32>.Ok(new PositiveF32(outVal)) : SynopResult<PositiveF32>.FromLastError(st);
        }
    }

    /// <summary>4-byte guaranteed non-negative finite f32 (`v &gt;= 0 &amp;&amp; finite`).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct NonNegativeF32
    {
        public readonly float Value;
        private NonNegativeF32(float v) => Value = v;

        public static unsafe SynopResult<NonNegativeF32> TryNew(float v)
        {
            float outVal = 0f;
            uint st = NativeMethodsCore.synop_validate_non_negative_f32(v, &outVal);
            return st == 0u ? SynopResult<NonNegativeF32>.Ok(new NonNegativeF32(outVal)) : SynopResult<NonNegativeF32>.FromLastError(st);
        }
    }

    /// <summary>4-byte guaranteed unit-interval finite f32 (`0.0 &lt;= v &lt;= 1.0`).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct UnitIntervalF32
    {
        public readonly float Value;
        private UnitIntervalF32(float v) => Value = v;

        public static unsafe SynopResult<UnitIntervalF32> TryNew(float v)
        {
            float outVal = 0f;
            uint st = NativeMethodsCore.synop_validate_unit_interval_f32(v, &outVal);
            return st == 0u ? SynopResult<UnitIntervalF32>.Ok(new UnitIntervalF32(outVal)) : SynopResult<UnitIntervalF32>.FromLastError(st);
        }
    }

    /// <summary>4-byte guaranteed finite log-probability (`v &lt;= 0 &amp;&amp; finite`).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct LogProbF32
    {
        public readonly float Value;
        private LogProbF32(float v) => Value = v;

        public static unsafe SynopResult<LogProbF32> TryNew(float v)
        {
            float outVal = 0f;
            uint st = NativeMethodsCore.synop_validate_log_prob_f32(v, &outVal);
            return st == 0u ? SynopResult<LogProbF32>.Ok(new LogProbF32(outVal)) : SynopResult<LogProbF32>.FromLastError(st);
        }
    }

    /// <summary>8-byte guaranteed non-zero device address (NULL excluded by construction).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public readonly struct DeviceAddr
    {
        public readonly ulong Value;
        private DeviceAddr(ulong raw) => Value = raw;

        public static SynopResult<DeviceAddr> TryNew(ulong raw)
        {
            if (!NativeMethodsCore.synop_is_valid_device_addr(raw))
            {
                return SynopResult<DeviceAddr>.Err(SynopStatus.ErrNullPointer, "DeviceAddr cannot be 0 (NULL)");
            }
            return SynopResult<DeviceAddr>.Ok(new DeviceAddr(raw));
        }
    }

    /// <summary>Managed snapshot of Rust's 4-byte lock-free `DeviceNumericStatus` latch.</summary>
    public readonly struct NumericStatusSnapshot
    {
        public readonly uint RawBits;
        public readonly uint FirstOpTag;
        public readonly bool IsClean;
        public readonly bool HasNan;
        public readonly bool HasPosInf;
        public readonly bool HasNegInf;

        internal NumericStatusSnapshot(SynopNumericStatusInfoNative raw)
        {
            RawBits = raw.RawBits;
            FirstOpTag = raw.FirstOpTag;
            IsClean = raw.IsClean != 0;
            HasNan = raw.HasNan != 0;
            HasPosInf = raw.HasPosInf != 0;
            HasNegInf = raw.HasNegInf != 0;
        }
    }

    /// <summary>Zero-GC slice validators, PanicFirewall TLS controls, and DeviceNumericStatus accessors.</summary>
    public static class SynopSafety
    {
        public static SynopStatus LastErrorCode() => (SynopStatus)NativeMethodsCore.synop_last_error_code();

        public static void ClearLastError() => NativeMethodsCore.synop_clear_last_error();

        public static unsafe SynopUnitResult ValidateF32Slice(ReadOnlySpan<float> data, out nuint badIndex)
        {
            nuint idx = 0;
            fixed (float* p = data)
            {
                uint st = NativeMethodsCore.synop_validate_f32_slice(p, (nuint)data.Length, &idx);
                badIndex = idx;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopUnitResult ValidateF64Slice(ReadOnlySpan<double> data, out nuint badIndex)
        {
            nuint idx = 0;
            fixed (double* p = data)
            {
                uint st = NativeMethodsCore.synop_validate_f64_slice(p, (nuint)data.Length, &idx);
                badIndex = idx;
                return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
            }
        }

        public static unsafe SynopResult<NumericStatusSnapshot> GetNumericStatusSnapshot()
        {
            SynopNumericStatusInfoNative raw = default;
            uint st = NativeMethodsCore.synop_numeric_status_snapshot(&raw);
            return st == 0u
                ? SynopResult<NumericStatusSnapshot>.Ok(new NumericStatusSnapshot(raw))
                : SynopResult<NumericStatusSnapshot>.FromLastError(st);
        }

        public static SynopUnitResult ClearNumericStatus()
        {
            uint st = NativeMethodsCore.synop_numeric_status_clear();
            return st == 0u ? SynopUnitResult.Ok() : SynopUnitResult.FromLastError(st);
        }
    }
}
