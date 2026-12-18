package rs.synop.safety;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import rs.synop.nativeabi.NativeCore;

/**
 * Rust-verified domain scalars, hardware address wrapper, and POD result records
 * backed directly by live {@code libsynop_ffi} validators.
 */
public final class DomainScalars {
    private DomainScalars() {}

    /** Proven-finite {@code f32} ({@code !NaN && !±Inf}). */
    public static final class FiniteF32 {
        private final float value;

        private FiniteF32(float value) {
            this.value = value;
        }

        public static SynopResult<FiniteF32> tryNew(float v) {
            return validateF32(NativeCore.SYNOP_VALIDATE_FINITE_F32, v, FiniteF32::new);
        }

        public float value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof FiniteF32 other)
                    && Float.floatToIntBits(value) == Float.floatToIntBits(other.value);
        }

        @Override
        public int hashCode() {
            return Float.hashCode(value);
        }

        @Override
        public String toString() {
            return "FiniteF32[" + value + "]";
        }
    }

    /** Proven-finite {@code f64} ({@code !NaN && !±Inf}). */
    public static final class FiniteF64 {
        private final double value;

        private FiniteF64(double value) {
            this.value = value;
        }

        public static SynopResult<FiniteF64> tryNew(double v) {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outVal = arena.allocate(ValueLayout.JAVA_DOUBLE);
                int status = (int) NativeCore.SYNOP_VALIDATE_FINITE_F64.invokeExact(v, outVal);
                if (status != SynopStatus.OK.code()) {
                    return SynopResult.fromNativeError(status);
                }
                return SynopResult.ok(new FiniteF64(outVal.get(ValueLayout.JAVA_DOUBLE, 0L)));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public double value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof FiniteF64 other)
                    && Double.doubleToLongBits(value) == Double.doubleToLongBits(other.value);
        }

        @Override
        public int hashCode() {
            return Double.hashCode(value);
        }

        @Override
        public String toString() {
            return "FiniteF64[" + value + "]";
        }
    }

    /** Strictly positive finite {@code f32} ({@code v > 0.0 && isFinite(v)}). */
    public static final class PositiveF32 {
        private final float value;

        private PositiveF32(float value) {
            this.value = value;
        }

        public static SynopResult<PositiveF32> tryNew(float v) {
            return validateF32(NativeCore.SYNOP_VALIDATE_POSITIVE_F32, v, PositiveF32::new);
        }

        public float value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof PositiveF32 other)
                    && Float.floatToIntBits(value) == Float.floatToIntBits(other.value);
        }

        @Override
        public int hashCode() {
            return Float.hashCode(value);
        }

        @Override
        public String toString() {
            return "PositiveF32[" + value + "]";
        }
    }

    /** Non-negative finite {@code f32} ({@code v >= 0.0 && isFinite(v)}). */
    public static final class NonNegativeF32 {
        private final float value;

        private NonNegativeF32(float value) {
            this.value = value;
        }

        public static SynopResult<NonNegativeF32> tryNew(float v) {
            return validateF32(NativeCore.SYNOP_VALIDATE_NON_NEGATIVE_F32, v, NonNegativeF32::new);
        }

        public float value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof NonNegativeF32 other)
                    && Float.floatToIntBits(value) == Float.floatToIntBits(other.value);
        }

        @Override
        public int hashCode() {
            return Float.hashCode(value);
        }

        @Override
        public String toString() {
            return "NonNegativeF32[" + value + "]";
        }
    }

    /** Unit-interval finite {@code f32} ({@code 0.0 <= v <= 1.0}). */
    public static final class UnitIntervalF32 {
        private final float value;

        private UnitIntervalF32(float value) {
            this.value = value;
        }

        public static SynopResult<UnitIntervalF32> tryNew(float v) {
            return validateF32(NativeCore.SYNOP_VALIDATE_UNIT_INTERVAL_F32, v, UnitIntervalF32::new);
        }

        public float value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof UnitIntervalF32 other)
                    && Float.floatToIntBits(value) == Float.floatToIntBits(other.value);
        }

        @Override
        public int hashCode() {
            return Float.hashCode(value);
        }

        @Override
        public String toString() {
            return "UnitIntervalF32[" + value + "]";
        }
    }

    /** Log-probability finite {@code f32} ({@code v <= 0.0 && isFinite(v)}). */
    public static final class LogProbF32 {
        private final float value;

        private LogProbF32(float value) {
            this.value = value;
        }

        public static SynopResult<LogProbF32> tryNew(float v) {
            return validateF32(NativeCore.SYNOP_VALIDATE_LOG_PROB_F32, v, LogProbF32::new);
        }

        public float value() {
            return value;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof LogProbF32 other)
                    && Float.floatToIntBits(value) == Float.floatToIntBits(other.value);
        }

        @Override
        public int hashCode() {
            return Float.hashCode(value);
        }

        @Override
        public String toString() {
            return "LogProbF32[" + value + "]";
        }
    }

    /** Non-zero hardware device address validated by {@code synop_is_valid_device_addr}. */
    public static final class DeviceAddr {
        private final long address;

        private DeviceAddr(long address) {
            this.address = address;
        }

        public static SynopResult<DeviceAddr> tryNew(long addr) {
            try {
                boolean valid = (boolean) NativeCore.SYNOP_IS_VALID_DEVICE_ADDR.invokeExact(addr);
                if (!valid) {
                    return SynopResult.err(
                            SynopStatus.ERR_NULL_POINTER,
                            "device address must be non-zero");
                }
                return SynopResult.ok(new DeviceAddr(addr));
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }

        public long address() {
            return address;
        }

        @Override
        public boolean equals(Object o) {
            return (o instanceof DeviceAddr other) && address == other.address;
        }

        @Override
        public int hashCode() {
            return Long.hashCode(address);
        }

        @Override
        public String toString() {
            return "DeviceAddr[0x" + Long.toHexString(address) + "]";
        }
    }

    /** Snapshot of the 4-byte {@code DeviceNumericStatus} latch ({@code SynopNumericStatusInfo}). */
    public record NumericStatusInfo(
            int rawBits,
            int firstOpTag,
            boolean isClean,
            boolean hasNan,
            boolean hasPosInf,
            boolean hasNegInf) {}

    /** Output metrics of {@code synop_rl_grpo_loss} ({@code SynopGrpoLossResult}). */
    public record GrpoLossResult(
            double totalLoss,
            double policyLoss,
            double klLoss,
            double clipFraction,
            double approxKl) {}

    @FunctionalInterface
    private interface FloatFactory<T> {
        T create(float validated);
    }

    private static <T> SynopResult<T> validateF32(
            MethodHandle validator,
            float v,
            FloatFactory<T> factory) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outVal = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) validator.invokeExact(v, outVal);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(factory.create(outVal.get(ValueLayout.JAVA_FLOAT, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
